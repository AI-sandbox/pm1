import torch as t
import torch.nn.functional as F

def smooth_l1(x: t.Tensor, y: t.Tensor, eps: float = 1e-3) -> t.Tensor:
    return t.sqrt((x - y) ** 2 + eps ** 2).mean()

def multiscale_l1(x: t.Tensor, y: t.Tensor, scales=(1, 2, 4, 8), weights=None) -> t.Tensor:
    if weights is None:
        weights = [1.0, 0.5, 0.25, 0.125][:len(scales)]
        wsum = sum(weights)
        weights = [w / wsum for w in weights]

    loss = x.new_tensor(0.0)
    for s, w in zip(scales, weights):
        if s == 1:
            xd, yd = x, y
        else:
            xd = F.avg_pool2d(x, kernel_size=s, stride=s)
            yd = F.avg_pool2d(y, kernel_size=s, stride=s)
        loss = loss + w * (xd - yd).abs().mean()
    return loss

def gaussian_window(window_size: int, sigma: float, device, dtype):
    coords = t.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = t.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).contiguous()
    return w

def ssim(
    x: t.Tensor,
    y: t.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    eps: float = 1e-6,
) -> t.Tensor:
    # SSIM is sensitive; do it in fp32
    x = x.float()
    y = y.float()
    
    if data_range is None:
        lo = t.minimum(x.amin(), y.amin()).detach()
        hi = t.maximum(x.amax(), y.amax()).detach()
        data_range = float((hi - lo).clamp_min(1e-3))

    B, C, H, W = x.shape
    w2d = gaussian_window(window_size, sigma, x.device, x.dtype)
    w2d = w2d.view(1, 1, window_size, window_size).repeat(C, 1, 1, 1)

    mu_x = F.conv2d(x, w2d, padding=window_size // 2, groups=C)
    mu_y = F.conv2d(y, w2d, padding=window_size // 2, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = F.conv2d(x * x, w2d, padding=window_size // 2, groups=C) - mu_x2
    sig_y2 = F.conv2d(y * y, w2d, padding=window_size // 2, groups=C) - mu_y2
    sig_xy = F.conv2d(x * y, w2d, padding=window_size // 2, groups=C) - mu_xy

    # avoid negative variances from precision
    sig_x2 = sig_x2.clamp_min(0.0)
    sig_y2 = sig_y2.clamp_min(0.0)

    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    num = (2 * mu_xy + c1) * (2 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)

    ssim_map = num / (den + eps)
    return ssim_map.mean()