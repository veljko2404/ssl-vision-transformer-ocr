"""Pieces shared by the sequence-level SSL methods (SeqCLR, DINO)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLMethod(nn.Module):
    """Interface used by pretrain.pretrain()."""

    def loss(self, x, step: int):
        """x: clean images [B, 1, H, W] in [0, 1]. Returns (loss, dict of detached logs)."""
        raise NotImplementedError

    def after_backward(self, step: int):
        pass

    def after_step(self, step: int):
        pass

    def downstream_encoder(self):
        """Encoder whose weights are transferred to the OCR model."""
        return self.encoder


def window_pool(cols: torch.Tensor, n_windows: int) -> torch.Tensor:
    """[B, T, d] column features -> [B, K, d]: K horizontal windows = K instances per image."""
    return F.adaptive_avg_pool1d(cols.transpose(1, 2), n_windows).transpose(1, 2)


@torch.no_grad()
def ink_windows(x: torch.Tensor, n_windows: int, dark_thr: float = 0.25, min_frac: float = 0.1):
    """
    Marks which of the K windows contain text, computed on the clean image.
    Empty background windows look the same in every image, so they are bad instances
    (false negatives for contrastive learning, trivial targets for distillation) and are
    excluded from the SSL losses. Same idea as the low-energy masking in the HFF model.

    x: [B, 1, H, W] in [0, 1] -> bool [B, K]
    """
    B = x.shape[0]
    bg = x.flatten(1).median(dim=1).values.view(B, 1, 1, 1)
    dark = ((bg - x) > dark_thr).float()
    dark = (F.avg_pool2d(dark, 3, stride=1, padding=1) > 0.5).float()   # removes isolated noise pixels
    col_ink = dark.amax(dim=2)                                           # [B, 1, W]
    frac = F.adaptive_avg_pool1d(col_ink, n_windows).squeeze(1)          # [B, K]
    valid = frac >= min_frac
    valid[torch.arange(B, device=x.device), frac.argmax(dim=1)] = True   # >= 1 instance per image
    return valid


@torch.no_grad()
def random_column_shift(x: torch.Tensor, patch_w: int, max_cols: int = 8, dark_thr: float = 0.25):
    """
    Shifts every image horizontally by a random whole number of patch columns (s * patch_w px),
    filling the uncovered side with background. The shift is limited per image so the text never
    leaves the frame. Returns (shifted images, s) with s: LongTensor [B] in columns.

    Used by DINO so the same characters appear at different absolute positions in the two views.
    Without it, both views have window k at the same position and the encoder can satisfy the
    loss by encoding *where* a window is (from the positional embedding) instead of *what* it shows.
    """
    B, _, H, W = x.shape
    dev = x.device
    bg = x.flatten(1).median(dim=1).values.view(B, 1, 1, 1)
    ink = ((bg - x) > dark_thr).float().amax(dim=2).squeeze(1)              # [B, W] columns with ink
    cols = torch.arange(W, device=dev).float()
    has = ink.sum(1) > 0
    first = torch.where(has, (ink * (W - cols) ).argmax(1).float(), torch.zeros(B, device=dev))
    last = torch.where(has, (ink * (cols + 1)).argmax(1).float(), torch.full((B,), W - 1.0, device=dev))
    left = (first // patch_w).clamp(max=max_cols)                           # free columns on the left
    right = ((W - 1 - last) // patch_w).clamp(max=max_cols)                 # free columns on the right
    s = (torch.rand(B, device=dev) * (left + right + 1)).floor() - left    # uniform in [-left, right]
    s = s.long()
    src = cols.long().view(1, W) - (s * patch_w).view(B, 1)                 # output col j <- input col j - shift
    inside = (src >= 0) & (src < W)
    idx = src.clamp(0, W - 1).view(B, 1, 1, W).expand(B, 1, H, W)
    out = torch.gather(x, 3, idx)
    out = torch.where(inside.view(B, 1, 1, W), out, bg)
    return out, s


def unshift_columns(cols: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """[B, T, d] column features of a shifted view -> aligned with the unshifted image (inverse of the shift)."""
    B, T, d = cols.shape
    idx = (torch.arange(T, device=cols.device).view(1, T) + s.view(B, 1)).clamp(0, T - 1)
    return torch.gather(cols, 1, idx.unsqueeze(-1).expand(B, T, d))
