import torch as t
import logging
import torch.nn as nn
import torch.nn.functional as F
from typing import List

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def weight_init(m):
    # linear layers outside the transformer
    # i.e., projection  (latent_dim -> d_model)
    # and un-projection (d_model -> latent_dim)
    # Keeping fan-in ≈ fan-out (Xavier/Glorot is a good match)
    if isinstance(m, nn.Linear) and not isinstance(m, nn.modules.activation.MultiheadAttention):
        nn.init.xavier_uniform_(m.weight) # preserves variance
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    
    # Transformer encoder layer
    # Multi-head Attention’s Q,K,V,O are all Linear; Vaswani et al. used
    # Xavier-uniform with the same gain, which is PyTorch’s default for
    # MultiheadAttention.  Re-apply to be explicit
    if isinstance(m, nn.MultiheadAttention):
        for name, p in m.named_parameters():
            if "in_proj_weight" in name or "out_proj.weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
    
    # Position-wise feed-forward (two linears inside EncoderLayer)
    if isinstance(m, nn.TransformerEncoderLayer):
        nn.init.xavier_uniform_(m.linear1.weight)
        nn.init.xavier_uniform_(m.linear2.weight)
        if m.linear1.bias is not None:
            nn.init.zeros_(m.linear1.bias)
        if m.linear2.bias is not None:
            nn.init.zeros_(m.linear2.bias)

    # LayerNorm: start as an identity transform.
    if isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)






def adapt_fusion_pos_embed_for_img_seq(
    state_dict: dict[str, t.Tensor],
    *,
    geno_seq_len: int,
    pheno_seq_len: int,
    new_img_seq_len: int,
    use_cls: bool,
    new_img_seq_ids: List[str] | None = None,
) -> dict[str, t.Tensor]:
    key = "fusion_model.pos_embed.weight"
    if key not in state_dict:
        return state_dict

    old_weight = state_dict[key]
    if old_weight.ndim != 2:
        return state_dict

    prefix_len = int(use_cls) + int(geno_seq_len) + int(pheno_seq_len)
    old_img_seq_len = old_weight.shape[0] - prefix_len
    if old_img_seq_len <= 0 or old_img_seq_len == int(new_img_seq_len):
        return state_dict

    d_model = old_weight.shape[1]
    new_total = prefix_len + int(new_img_seq_len)
    new_weight = old_weight.new_empty((new_total, d_model))
    new_weight[:prefix_len] = old_weight[:prefix_len]

    old_img_weight = old_weight[prefix_len:]
    if old_img_seq_len == 2 and new_img_seq_ids is not None and len(new_img_seq_ids) == int(new_img_seq_len):
        eye_to_idx = {"left": 0, "right": 1}
        mapped = []
        for seq_id in new_img_seq_ids:
            eye_name = str(seq_id).split("_", 1)[0]
            if eye_name not in eye_to_idx:
                mapped = []
                break
            mapped.append(eye_to_idx[eye_name])
        if mapped:
            idx = t.as_tensor(mapped, dtype=t.long, device=old_img_weight.device)
            new_weight[prefix_len:] = old_img_weight.index_select(0, idx)
        else:
            resized = F.interpolate(
                old_img_weight.T.unsqueeze(0),
                size=int(new_img_seq_len),
                mode="linear",
                align_corners=False,
            ).squeeze(0).T
            new_weight[prefix_len:] = resized
    elif old_img_seq_len == 2 and new_img_seq_len % 2 == 0:
        half = new_img_seq_len // 2
        new_weight[prefix_len : prefix_len + half] = old_img_weight[0].expand(half, -1)
        new_weight[prefix_len + half :] = old_img_weight[1].expand(half, -1)
    else:
        resized = F.interpolate(
            old_img_weight.T.unsqueeze(0),
            size=int(new_img_seq_len),
            mode="linear",
            align_corners=False,
        ).squeeze(0).T
        new_weight[prefix_len:] = resized

    new_state = dict(state_dict)
    new_state[key] = new_weight
    log.info(
        "Adapted fusion positional embeddings from %s image tokens to %s image tokens.",
        old_img_seq_len,
        new_img_seq_len,
    )
    return new_state
