"""
Batched GPU augmentations for text-line images in [0, 1] (dark text on light background).

All geometric transforms are small, so the left-to-right order and the approximate
horizontal position of characters are preserved. This matters for the sequence-level
SSL objectives (SeqCLR, DINO), which match window k of one view with window k of the other.
"""
import math
import torch
import torch.nn.functional as F

AUG = {
    # fine-tuning and MAE
    "light":  dict(rot=2.0, shear=0.10, scale=0.05, tx=4.0, ty=3.0,
                   p_photo=0.3, p_blur=0.1, noise=0.03, p_erase=0.0),
    # views for contrastive / self-distillation
    "strong": dict(rot=3.0, shear=0.20, scale=0.05, tx=4.0, ty=4.0,
                   p_photo=0.8, p_blur=0.4, noise=0.08, p_erase=0.3),
}


def _u(n, lo, hi, device):
    return torch.rand(n, device=device) * (hi - lo) + lo


def random_affine(x, rot, shear, scale, tx, ty):
    """Per-sample rotation/shear/scale/translation defined in pixel space (aspect-ratio correct)."""
    B, _, H, W = x.shape
    dev = x.device
    a = torch.deg2rad(_u(B, -rot, rot, dev))
    sh = _u(B, -shear, shear, dev)
    s = _u(B, 1 - scale, 1 + scale, dev)
    c, si = a.cos(), a.sin()
    # A = R(a) @ [[1, sh], [0, 1]] / s  (maps output pixel coords -> input pixel coords)
    a00, a01 = c / s, (c * sh - si) / s
    a10, a11 = si / s, (si * sh + c) / s
    t_x, t_y = _u(B, -tx, tx, dev), _u(B, -ty, ty, dev)
    theta = torch.stack([
        torch.stack([a00, a01 * H / W, 2 * t_x / W], dim=1),
        torch.stack([a10 * W / H, a11, 2 * t_y / H], dim=1),
    ], dim=1)                                                       # [B, 2, 3], normalized coords
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _gaussian_blur(x, sigma: float):
    r = 2
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    return F.conv2d(x, k.view(1, 1, -1, 1))


def photometric(x, p_photo, p_blur, noise):
    B, dev = x.shape[0], x.device
    shape = (B, 1, 1, 1)
    on = (torch.rand(shape, device=dev) < p_photo).to(x.dtype)
    c = _u(B, 0.6, 1.4, dev).view(shape)                                   # contrast
    b = _u(B, -0.15, 0.15, dev).view(shape)                                # brightness
    g = torch.exp(_u(B, math.log(0.6), math.log(1.6), dev)).view(shape)    # gamma
    y = (((x - 0.5) * c + 0.5 + b).clamp(1e-4, 1)) ** g
    x = on * y + (1 - on) * x

    if p_blur > 0:
        sigma = float(torch.empty(1).uniform_(0.5, 1.2))
        blur_on = torch.rand(shape, device=dev) < p_blur
        x = torch.where(blur_on, _gaussian_blur(x, sigma), x)

    if noise > 0:
        x = x + torch.randn_like(x) * _u(B, 0, noise, dev).view(shape)
    return x.clamp(0, 1)


def stripe_erase(x, p, max_stripes=3, wmin=4, wmax=14):
    """Replaces up to 3 random vertical stripes with background (partial character occlusion)."""
    B, _, H, W = x.shape
    dev = x.device
    cols = torch.arange(W, device=dev).view(1, W)
    mask = torch.zeros(B, W, dtype=torch.bool, device=dev)
    for i in range(max_stripes):
        start = torch.randint(0, W - wmax, (B, 1), device=dev)
        width = torch.randint(wmin, wmax + 1, (B, 1), device=dev)
        on = torch.ones(B, 1, dtype=torch.bool, device=dev) if i == 0 else torch.rand(B, 1, device=dev) < 0.5
        mask |= (cols >= start) & (cols < start + width) & on
    mask &= (torch.rand(B, 1, device=dev) < p)
    bg = x.flatten(1).median(dim=1).values.view(B, 1, 1, 1)
    return torch.where(mask.view(B, 1, 1, W), bg, x)


def augment(x, strength: str = "light"):
    """x: [B, 1, H, W] in [0, 1]. Runs in fp32 even inside an autocast region."""
    cfg = AUG[strength]
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        x = random_affine(x, cfg["rot"], cfg["shear"], cfg["scale"], cfg["tx"], cfg["ty"])
        x = photometric(x, cfg["p_photo"], cfg["p_blur"], cfg["noise"])
        if cfg["p_erase"] > 0:
            x = stripe_erase(x, cfg["p_erase"])
    return x
