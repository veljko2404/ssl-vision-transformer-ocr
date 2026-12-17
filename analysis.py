"""Analysis tools for the notebook: PCA of patch features, attention distance, throughput."""
import time
import torch
import torch.nn.functional as F

from config import IMG_H, IMG_W, DEVICE
from models.vision_transformer import VisionTransformerEncoder
from train_utils import amp_setup, autocast, sync


def load_encoder(path=None, device=DEVICE) -> VisionTransformerEncoder:
    """Pretrained encoder from pretrained_<method>.pt, or a randomly initialized one if path is None."""
    enc = VisionTransformerEncoder()
    if path is not None:
        enc.load_state_dict(torch.load(path, map_location="cpu")["encoder"])
    return enc.to(device).eval()


@torch.no_grad()
def pca_rgb(encoder: VisionTransformerEncoder, x: torch.Tensor):
    """
    Projects all patch tokens of a batch on their first 3 principal components and shows them as RGB
    (the visualization used in DINO / DINOv2). Patches with similar features get similar colours,
    so a good encoder separates strokes, character parts and background without any labels.
    Returns numpy [B, H, W, 3].
    """
    tokens = encoder(x).float()                         # [B, N, d]
    B, N, d = tokens.shape
    flat = tokens.reshape(-1, d)
    flat = flat - flat.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(flat, q=3, center=False)
    proj = flat @ V[:, :3]
    lo, hi = proj.quantile(0.01, dim=0), proj.quantile(0.99, dim=0)
    proj = ((proj - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    gh, gw = encoder.grid
    rgb = proj.view(B, gh, gw, 3).permute(0, 3, 1, 2)
    rgb = F.interpolate(rgb, size=(IMG_H, IMG_W), mode="nearest")
    return rgb.permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def mean_attention_distance(encoder: VisionTransformerEncoder, x: torch.Tensor) -> torch.Tensor:
    """
    Average distance (in pixels) between a query patch and the patches it attends to,
    per layer and head. Low values = local attention (convolution-like), high = global.
    Returns [depth, heads].
    """
    _, attns = encoder(x, return_attn=True)
    gh, gw = encoder.grid
    ph, pw = encoder.patch
    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    cy = (ys.flatten().float() + 0.5) * ph
    cx = (xs.flatten().float() + 0.5) * pw
    D = ((cy[:, None] - cy[None]) ** 2 + (cx[:, None] - cx[None]) ** 2).sqrt().to(x.device)   # [N, N]
    return torch.stack([(a.float() * D).sum(-1).mean(dim=(0, 2)).cpu() for a in attns])


@torch.no_grad()
def throughput(model, batch_size=256, iters=20, warmup=5, device=DEVICE) -> float:
    """Inference images/second on random input (weights do not matter for speed)."""
    model = model.to(device).eval()
    amp_dtype, _ = amp_setup(device)
    x = torch.rand(batch_size, 1, IMG_H, IMG_W, device=device)
    with autocast(amp_dtype):
        for _ in range(warmup):
            model(x)
        sync(device)
        t0 = time.time()
        for _ in range(iters):
            model(x)
        sync(device)
    return batch_size * iters / (time.time() - t0)


@torch.no_grad()
def gflops(model, device="cpu") -> float:
    """Forward GFLOPs for one 64x288 image (multiply-add = 2 FLOPs), counted with torch's FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode
    model = model.to(device).eval()
    x = torch.rand(1, 1, IMG_H, IMG_W, device=device)
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9
