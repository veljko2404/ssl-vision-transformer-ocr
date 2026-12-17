"""Pieces shared by the sequence-level SSL methods (SeqCLR, DINO)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLMethod(nn.Module):
    """Interface used by pretrain_ssl.pretrain()."""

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
