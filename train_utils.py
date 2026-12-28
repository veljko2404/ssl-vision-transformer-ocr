"""Training helpers shared by pretraining and fine-tuning."""
import contextlib
import math
import torch


def lr_at(step: int, total: int, warmup: int, base_lr: float, min_ratio: float = 0.01) -> float:
    """Linear warmup, then cosine decay to min_ratio * base_lr (same schedule as the CNN notebooks, per step)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def set_lr(optimizer, lr: float):
    for g in optimizer.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


def _layer_id(name: str, depth: int) -> int:
    """0 = patch embedding, 1..depth = Transformer blocks, depth+1 = final norm / heads."""
    name = name.split("encoder.", 1)[-1] if "encoder." in name else name
    if name.startswith("patch_embed"):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    return depth + 1


def param_groups(model, weight_decay: float, llrd: float = 1.0, depth: int = 6):
    """AdamW groups: no weight decay on biases / norms / tokens, optional layer-wise LR decay."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or name.endswith(".bias") or "token" in name
        layer = _layer_id(name, depth) if llrd < 1.0 else depth + 1
        scale = llrd ** (depth + 1 - layer)
        key = (layer, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else weight_decay, "lr_scale": scale}
        groups[key]["params"].append(p)
    return list(groups.values())


def amp_setup(device):
    """
    bf16 on Ampere or newer (A100, L4: compute capability >= 8), fp16 + GradScaler on older GPUs
    (T4 = 7.5, V100 = 7.0), nothing on CPU. T4 reports bf16 as "supported" but only emulates it,
    which is several times slower than its fp16 tensor cores.
    """
    if str(device).startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = None
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    return dtype, scaler


def autocast(dtype):
    return torch.autocast(device_type="cuda", dtype=dtype) if dtype is not None else contextlib.nullcontext()


def sync(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def fmt_time(seconds: float) -> str:
    """3725 -> '1h 02m', 135 -> '2m 15s', 9 -> '9s'."""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"
