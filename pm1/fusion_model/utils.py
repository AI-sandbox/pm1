import torch.nn as nn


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
