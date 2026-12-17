"""
Tiny Vision Transformer for line-level OCR trained with CTC (< 1M parameters).

Input  : [B, 1, 64, 288] grayscale in [0, 1]  (pixel values / 255)
Tokens : 16x4 patches -> 4 x 72 grid = 288 tokens, d = 128
Output : [72, B, NUM_CLASSES] CTC logits      (same layout as the HFF CNN models)

The encoder is shared by all self-supervised methods (MAE, SeqCLR, DINO);
only VisionTransformerEncoder weights are transferred to the OCR model.
"""
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (IMG_H, IMG_W, PATCH, EMBED_DIM, DEPTH, HEADS, MLP_RATIO, ALIBI,
                        MAX_PARAMS, NUM_CLASSES)


def sincos_pos_embed_2d(gh: int, gw: int, dim: int) -> torch.Tensor:
    """Fixed 2D sin-cos positional embedding (as in MAE). Returns [gh*gw, dim], row-major."""
    assert dim % 4 == 0

    def emb_1d(pos: torch.Tensor, d: int) -> torch.Tensor:
        omega = torch.arange(d // 2, dtype=torch.float64) / (d / 2.0)
        omega = 1.0 / (10000 ** omega)
        out = pos.reshape(-1, 1).double() * omega.reshape(1, -1)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    return torch.cat([emb_1d(ys, dim // 2), emb_1d(xs, dim // 2)], dim=1).float()


class DropPath(nn.Module):
    """Stochastic depth: drops the whole residual branch per sample."""
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


def alibi_slopes(heads: int) -> torch.Tensor:
    """Per-head distance penalties: 1, 1/2, 1/4, ... (4 heads -> 1, .5, .25, .125)."""
    return torch.tensor([2.0 ** -i for i in range(heads)])


def distance_bias(coords: torch.Tensor, slopes: torch.Tensor) -> torch.Tensor:
    """
    2D ALiBi attention bias (as used for ViTs by CROMA, Fuller et al., NeurIPS 2023).
    coords : [B, L, 2] patch centres in units of the patch width (4 px)
    returns: [B, heads, L, L] = -slope_h * euclidean distance(i, j)
    Gives every head a fixed preference for nearby patches (strong for head 0, weak for
    the last head) without any parameters. Works for any subset of tokens, so it is
    compatible with MAE token dropping.
    """
    d = torch.cdist(coords, coords)                                   # [B, L, L]
    return -slopes.view(1, -1, 1, 1).to(d) * d.unsqueeze(1)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, bias=None, return_attn: bool = False):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        if bias is not None:
            bias = bias.to(q.dtype)
        if return_attn:  # explicit path, only used for analysis
            logits = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
            attn = (logits if bias is None else logits + bias).softmax(dim=-1)
            out = attn @ v
        else:            # fused attention kernel for training
            attn = None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(B, N, C)), attn


class Block(nn.Module):
    """Pre-norm Transformer block (same structure as norm_first=True in the CNN models)."""
    def __init__(self, dim: int, heads: int, mlp_ratio: float, drop_path: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x, bias=None, return_attn: bool = False):
        a, attn = self.attn(self.norm1(x), bias, return_attn)
        x = x + self.drop_path(a)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return (x, attn) if return_attn else x


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class VisionTransformerEncoder(nn.Module):
    def __init__(self, img_size=(IMG_H, IMG_W), patch=PATCH, dim=EMBED_DIM, depth=DEPTH,
                 heads=HEADS, mlp_ratio=MLP_RATIO, drop_path: float = 0.0, alibi: bool = ALIBI):
        super().__init__()
        self.patch = patch
        self.grid = (img_size[0] // patch[0], img_size[1] // patch[1])   # (4, 72)
        self.num_patches = self.grid[0] * self.grid[1]                   # 288
        self.dim, self.depth = dim, depth

        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        self.register_buffer("pos_embed", sincos_pos_embed_2d(*self.grid, dim).unsqueeze(0),
                             persistent=False)
        # patch centres in units of the patch width, row-major: [1, N, 2]
        ys, xs = torch.meshgrid(torch.arange(self.grid[0]), torch.arange(self.grid[1]), indexing="ij")
        coords = torch.stack([ys.flatten() * patch[0] / patch[1], xs.flatten()], dim=-1).float()
        self.register_buffer("coords", coords.unsqueeze(0), persistent=False)
        self.alibi = alibi
        self.register_buffer("slopes", alibi_slopes(heads), persistent=False)
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)

        self.apply(_init_weights)
        w = self.patch_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.patch_embed.bias)

    def embed(self, x):
        x = (x - 0.5) / 0.5                                                   # [0,1] -> [-1,1]
        return self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed  # [B, N, d]

    def forward(self, x, ids_keep=None, return_attn: bool = False):
        """
        x        : [B, 1, H, W] in [0, 1]
        ids_keep : [B, L] indices of visible patches (MAE); None = all patches
        returns  : [B, L, d] normalized tokens (and per-layer attention maps if return_attn)
        """
        t = self.embed(x)
        coords = self.coords
        if ids_keep is not None:
            t = torch.gather(t, 1, ids_keep.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
            coords = torch.gather(coords.expand(t.shape[0], -1, -1), 1, ids_keep.unsqueeze(-1).expand(-1, -1, 2))
        bias = distance_bias(coords, self.slopes) if self.alibi else None
        attns = []
        for blk in self.blocks:
            if return_attn:
                t, a = blk(t, bias, True)
                attns.append(a)
            else:
                t = blk(t, bias)
        t = self.norm(t)
        return (t, attns) if return_attn else t

    def to_columns(self, tokens):
        """[B, gh*gw, d] -> [B, gw, d]: average the rows of every column -> CTC timesteps."""
        B, _, d = tokens.shape
        return tokens.view(B, self.grid[0], self.grid[1], d).mean(1)


class VisionTransformerOCR(nn.Module):
    """ViT encoder + per-column linear CTC classifier."""
    def __init__(self, encoder: VisionTransformerEncoder, num_classes: int = NUM_CLASSES, linear_probe: bool = False):
        super().__init__()
        self.encoder = encoder
        self.linear_probe = linear_probe
        # MAE-style linear probe: BatchNorm without affine params in front of the linear layer
        self.head_norm = nn.BatchNorm1d(encoder.dim, affine=False) if linear_probe else nn.Identity()
        self.head = nn.Linear(encoder.dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        if linear_probe:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

        n = count_params(self)
        if n > MAX_PARAMS:
            warnings.warn(f"VisionTransformerOCR has {n:,} parameters (> budget of {MAX_PARAMS:,})")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.linear_probe:
            self.encoder.eval()   # frozen encoder: no drop-path / statistics updates
        return self

    def features(self, x):
        return self.encoder.to_columns(self.encoder(x))   # [B, T, d]

    def forward(self, x):
        if self.linear_probe:
            with torch.no_grad():
                cols = self.features(x)
        else:
            cols = self.features(x)
        B, T, d = cols.shape
        cols = self.head_norm(cols.reshape(B * T, d)).reshape(B, T, d)
        return self.head(cols).permute(1, 0, 2)   # [T, B, C]


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def param_breakdown(model: VisionTransformerOCR) -> dict:
    enc = model.encoder
    return {
        "patch_embed": count_params(enc.patch_embed),
        "pos_embed (fixed sin-cos)": 0,
        "transformer blocks": count_params(enc.blocks),
        "final norm": count_params(enc.norm),
        "CTC head": count_params(model.head),
        "total": count_params(model),
    }


def load_vision_transformer_ocr(path, device="cpu") -> VisionTransformerOCR:
    """Loads a fine-tuned checkpoint saved by finetune.finetune()."""
    ckpt = torch.load(path, map_location=device)
    model = VisionTransformerOCR(VisionTransformerEncoder(), NUM_CLASSES, linear_probe=ckpt["result"]["mode"] == "linear")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
