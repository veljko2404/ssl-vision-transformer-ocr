"""
Masked Autoencoder (He et al., CVPR 2022) adapted to text-line images.

The encoder sees only the visible 25% of the 16x4 patches; a light decoder (discarded
after pretraining) reconstructs the pixels of the masked patches.

mask_mode="random" : standard patch-wise masking
mask_mode="column" : whole vertical columns are masked (MaskOCR-style). The model cannot
                     copy pixels from the patch above/below, so it has to use horizontal
                     context (neighbouring strokes and characters).
"""
import torch
import torch.nn as nn

from config_ssl import (MAE_MASK_RATIO, MAE_MASK_MODE, MAE_DEC_DIM, MAE_DEC_DEPTH,
                        MAE_DEC_HEADS, MAE_NORM_PIX_EPS)
from models.vit_ocr import Block, sincos_pos_embed_2d, _init_weights
from ssl_methods.augment import augment
from ssl_methods.common import SSLMethod


class MAE(SSLMethod):
    def __init__(self, encoder, mask_ratio=MAE_MASK_RATIO, mask_mode=MAE_MASK_MODE,
                 dec_dim=MAE_DEC_DIM, dec_depth=MAE_DEC_DEPTH, dec_heads=MAE_DEC_HEADS,
                 norm_pix_eps=MAE_NORM_PIX_EPS):
        super().__init__()
        assert mask_mode in ("random", "column")
        self.encoder = encoder
        self.mask_ratio, self.mask_mode, self.eps = mask_ratio, mask_mode, norm_pix_eps
        gh, gw = encoder.grid
        ph, pw = encoder.patch

        self.dec_embed = nn.Linear(encoder.dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.register_buffer("dec_pos", sincos_pos_embed_2d(gh, gw, dec_dim).unsqueeze(0), persistent=False)
        self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_heads, 2.0) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.dec_pred = nn.Linear(dec_dim, ph * pw)

        for m in [self.dec_embed, self.dec_blocks, self.dec_norm, self.dec_pred]:
            m.apply(_init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    # ── patch <-> image (row-major, same order as Conv2d patch embedding) ──
    def patchify(self, x):
        B = x.shape[0]
        (gh, gw), (ph, pw) = self.encoder.grid, self.encoder.patch
        return x.view(B, gh, ph, gw, pw).permute(0, 1, 3, 2, 4).reshape(B, gh * gw, ph * pw)

    def unpatchify(self, p):
        B = p.shape[0]
        (gh, gw), (ph, pw) = self.encoder.grid, self.encoder.patch
        return p.view(B, gh, gw, ph, pw).permute(0, 1, 3, 2, 4).reshape(B, 1, gh * ph, gw * pw)

    def make_mask(self, B, device):
        gh, gw = self.encoder.grid
        N = gh * gw
        if self.mask_mode == "column":
            keep_cols = max(1, int(round(gw * (1 - self.mask_ratio))))
            len_keep = keep_cols * gh
            # same noise for every patch of a column -> whole columns are kept or masked
            noise = torch.rand(B, 1, gw, device=device).expand(B, gh, gw).reshape(B, N)
        else:
            len_keep = int(N * (1 - self.mask_ratio))
            noise = torch.rand(B, N, device=device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        mask = torch.ones(B, N, device=device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)       # 1 = masked
        return ids_keep, ids_restore, mask

    def _forward(self, x):
        B = x.shape[0]
        N = self.encoder.num_patches
        ids_keep, ids_restore, mask = self.make_mask(B, x.device)

        latent = self.encoder(x, ids_keep=ids_keep)     # [B, L, d], only visible patches
        y = self.dec_embed(latent)
        D = y.shape[-1]
        y = torch.cat([y, self.mask_token.to(y.dtype).expand(B, N - y.shape[1], D)], dim=1)
        y = torch.gather(y, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D)) + self.dec_pos
        for blk in self.dec_blocks:
            y = blk(y)
        return self.dec_pred(self.dec_norm(y)), mask    # [B, N, ph*pw], [B, N]

    def _target(self, x):
        t = self.patchify(x)
        mean, var = t.mean(-1, keepdim=True), t.var(-1, keepdim=True)
        return (t - mean) / (var + self.eps).sqrt(), mean, var

    def loss(self, x, step):
        x = augment(x, "light")
        pred, mask = self._forward(x)
        target, _, _ = self._target(x)
        per_patch = ((pred.float() - target) ** 2).mean(-1)
        loss = (per_patch * mask).sum() / mask.sum()
        return loss, {"loss": loss.detach()}

    @torch.no_grad()
    def reconstruct(self, x):
        """Returns (masked input, reconstruction with visible patches pasted back), both [B,1,H,W].
        As in the MAE demos, the normalized prediction is mapped back with the true patch mean/std."""
        pred, mask = self._forward(x)
        target, mean, var = self._target(x)
        pix = pred.float() * (var + self.eps).sqrt() + mean
        patches = self.patchify(x)
        m = mask.unsqueeze(-1)
        recon = self.unpatchify(pix * m + patches * (1 - m)).clamp(0, 1)
        masked = self.unpatchify(patches * (1 - m) + 0.5 * m)
        return masked, recon
