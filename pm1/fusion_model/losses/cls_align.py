import torch as t
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F


class CLSAlignLoss(t.nn.Module):
    """Missingness-invariant multi-positive SigLIP contrastive loss (paper Eq. 2).

    Contrasts every view (i, j) in the augmented batch against every other view
    (i', j') != (i, j) across all samples and modality availabilities:

        L_CL(B) = -(1 / N_B) * sum_{(i,j)} sum_{(i',j') != (i,j)}
                  log sigmoid( y_{(i,j),(i',j')} * (tau * z_{i,j} . z_{i',j'} + b) )

    where y = +1 if i == i' (same sample, different modality-subset view) and -1
    otherwise, tau = exp(logit_temp) clamped at max_logit_temp, and N_B is the
    total number of views across all devices.
    """

    def __init__(self, tau: float = 0.1, init_bias: float = -10.0, max_logit_temp: float = 100.0) -> None:
        super().__init__()
        self.logit_temp = t.nn.Parameter(t.log(t.tensor(1.0 / tau)))
        self.bias = t.nn.Parameter(t.tensor(float(init_bias)))
        self.max_logit_temp = float(max_logit_temp)

    def forward(self, z_cls: t.Tensor, sample_ids: t.Tensor) -> t.Tensor:
        """Compute the all-views contrastive loss.

        Args:
            z_cls: (N, D) CLS embeddings for all views on the local device.
            sample_ids: (N,) non-negative integer tensor mapping each view to its
                local sample index (views sharing a sample_id on the same rank are
                positives).
        """
        with t.amp.autocast(device_type=z_cls.device.type, enabled=False):
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                return self._forward_distributed(z_cls, sample_ids)
            return self._forward_local(z_cls, sample_ids)

    def _zero_loss(self, z_cls: t.Tensor) -> t.Tensor:
        return z_cls.sum() * 0.0 + 0.0 * (self.logit_temp + self.bias)

    def _forward_local(self, z_cls: t.Tensor, sample_ids: t.Tensor) -> t.Tensor:
        n = z_cls.shape[0]
        if n < 2:
            return self._zero_loss(z_cls)

        z = F.normalize(z_cls.float(), dim=-1)
        temp = self.logit_temp.exp().clamp(max=self.max_logit_temp)
        logits = (z @ z.T) * temp + self.bias

        same_sample = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
        labels = t.where(same_sample, logits.new_tensor(1.0), logits.new_tensor(-1.0))
        valid_pairs = ~t.eye(n, dtype=t.bool, device=z.device)

        pair_losses = -F.logsigmoid(labels * logits)
        return (pair_losses * valid_pairs.to(pair_losses.dtype)).sum() / float(n)

    def _forward_distributed(self, z_cls: t.Tensor, sample_ids: t.Tensor) -> t.Tensor:
        """All-pairs Eq. 2 across all DDP ranks with exact global gradients.

        Uses differentiable all_gather so cross-rank and intra-rank pairs both
        receive symmetric row + column gradients. Each rank computes its local
        rows scaled by (world / N_global), so averaging across ranks (standard DDP
        reduction + all_reduce AVG on cls_align params) matches L_CL(B_global)
        identically.
        """
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = z_cls.device
        n_local = z_cls.shape[0]
        D = z_cls.shape[1]

        # Gather view counts from all ranks so every rank agrees on padding & exit.
        local_n_t = t.tensor(n_local, device=device, dtype=t.long)
        size_tensors = [t.zeros_like(local_n_t) for _ in range(world)]
        dist.all_gather(size_tensors, local_n_t)
        sizes = [int(s.item()) for s in size_tensors]
        total_n = sum(sizes)
        if total_n < 2:
            return self._zero_loss(z_cls)

        max_n = max(sizes)
        z_norm = F.normalize(z_cls.float(), dim=-1)
        if n_local < max_n:
            z_padded = F.pad(z_norm, (0, 0, 0, max_n - n_local))
        else:
            z_padded = z_norm

        # Differentiable all_gather keeps gradients for all ranks' slices.
        gathered_z = dist_nn.all_gather(z_padded)
        z_all = t.cat(gathered_z, dim=0)  # (world * max_n, D)

        # Globally unique non-negative sample IDs: local_id * world + rank (-1 for padding).
        local_ids = sample_ids.to(device=device, dtype=t.long) * world + rank
        ids_padded = t.full((max_n,), -1, device=device, dtype=t.long)
        if n_local > 0:
            ids_padded[:n_local] = local_ids
        gathered_ids = [t.empty_like(ids_padded) for _ in range(world)]
        dist.all_gather(gathered_ids, ids_padded)
        ids_all = t.cat(gathered_ids, dim=0)  # (world * max_n,)

        if n_local == 0:
            # Keep z_all in the autograd graph so all_gather backward runs on this rank.
            return z_all.sum() * 0.0 + self._zero_loss(z_cls)

        real_mask = t.zeros(world * max_n, dtype=t.bool, device=device)
        for r, s in enumerate(sizes):
            if s > 0:
                real_mask[r * max_n : r * max_n + s] = True

        temp = self.logit_temp.exp().clamp(max=self.max_logit_temp)
        logits = (z_norm @ z_all.T) * temp + self.bias  # (n_local, world * max_n)

        same_sample = local_ids.unsqueeze(1) == ids_all.unsqueeze(0)
        labels = t.where(same_sample, logits.new_tensor(1.0), logits.new_tensor(-1.0))

        # Exclude padding columns and the exact self-pair (i, j) == (i', j').
        valid_pairs = real_mask.unsqueeze(0).expand(n_local, -1).clone()
        row_idx = t.arange(n_local, device=device)
        valid_pairs[row_idx, rank * max_n + row_idx] = False

        pair_losses = -F.logsigmoid(labels * logits)
        return (pair_losses * valid_pairs.to(pair_losses.dtype)).sum() * (float(world) / float(total_n))
