import torch as t
import torch.distributed as dist
import torch.nn.functional as F


class CLSAlignLoss(t.nn.Module):
    def __init__(self, tau: float = 0.1, init_bias: float = -10.0, max_logit_temp: float = 100.0) -> None:
        super().__init__()
        self.logit_temp = t.nn.Parameter(t.log(t.tensor(1.0 / tau)))
        self.bias = t.nn.Parameter(t.tensor(float(init_bias)))
        self.max_logit_temp = float(max_logit_temp)

    def forward(self, cls_a: t.Tensor, cls_b: t.Tensor) -> t.Tensor:
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            return self._forward_distributed(cls_a, cls_b)
        return self._forward_local(cls_a, cls_b)

    def _forward_local(self, cls_a: t.Tensor, cls_b: t.Tensor) -> t.Tensor:
        """SigLIP-style pairwise contrastive loss between paired CLS views."""
        n = cls_a.shape[0]
        if n < 2:
            return cls_a.sum() * 0.0

        a = F.normalize(cls_a.float(), dim=-1)
        b = F.normalize(cls_b.float(), dim=-1)
        logits = (a @ b.T) * self.logit_temp.exp().clamp(max=self.max_logit_temp) + self.bias
        labels = 2 * t.eye(n, device=a.device) - 1
        return -F.logsigmoid(labels * logits).sum() / n

    def _forward_distributed(self, cls_a: t.Tensor, cls_b: t.Tensor) -> t.Tensor:
        """
        SigLIP-style loss with negatives all-gathered from all DDP ranks.
        Each rank contributes its local rows; DDP gradient averaging gives the global loss.

        Always calls dist.all_gather — even for empty inputs — so that all ranks execute
        the same number of collective operations regardless of batch composition.
        """
        rank = dist.get_rank()
        world = dist.get_world_size()
        D = cls_b.shape[1] if cls_b.ndim == 2 else cls_a.shape[1]

        # All-gather b across ranks (variable N per rank) ─────────────────────────
        local_n_b = t.tensor(cls_b.shape[0], device=cls_b.device, dtype=t.long)
        size_tensors = [t.zeros_like(local_n_b) for _ in range(world)]
        dist.all_gather(size_tensors, local_n_b)
        b_sizes = [int(s.item()) for s in size_tensors]
        max_n_b = max(b_sizes) if max(b_sizes) > 0 else 1  # avoid zero-size padded tensor

        b_padded = cls_b.new_zeros(max_n_b, D)
        if cls_b.shape[0] > 0:
            b_padded[:cls_b.shape[0]] = cls_b

        gathered_b = [cls_b.new_zeros(max_n_b, D) for _ in range(world)]
        dist.all_gather(gathered_b, b_padded.detach())
        gathered_b[rank] = b_padded   # restore gradient connection for local slice
        b_all = t.cat(gathered_b, dim=0)   # (world * max_n_b, D)

        n_local = cls_a.shape[0]
        if n_local < 1:
            return cls_a.sum() * 0.0

        # Real-row mask: exclude padding introduced by variable-size all_gather
        real_mask = t.zeros(world * max_n_b, dtype=t.bool, device=cls_a.device)
        for r, s in enumerate(b_sizes):
            real_mask[r * max_n_b : r * max_n_b + s] = True

        a_norm = F.normalize(cls_a.float(), dim=-1)          # (n_local, D)
        b_all_norm = F.normalize(b_all.float(), dim=-1)      # (world*max_n_b, D)

        temp = self.logit_temp.exp().clamp(max=self.max_logit_temp)
        logits = a_norm @ b_all_norm.T * temp + self.bias    # (n_local, world*max_n_b)

        # Labels: +1 for matched local pairs, -1 for all others
        b_offset = rank * max_n_b
        labels = -t.ones_like(logits)
        for i in range(n_local):
            labels[i, b_offset + i] = 1.0

        return -F.logsigmoid(labels[:, real_mask] * logits[:, real_mask]).sum() / n_local
