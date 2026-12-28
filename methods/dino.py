"""
DINO: self-distillation with no labels (Caron et al., ICCV 2021), applied per window.

A student ViT is trained to match the output distribution of a teacher ViT whose weights
are an exponential moving average (EMA) of the student. No negative pairs are used;
collapse is avoided by centering (subtracting a running mean of teacher outputs) and
sharpening (low teacher temperature).

Differences from the original, chosen for text lines and a 1M-parameter model:
- the student's view is shifted horizontally by a random number of columns and its column
  features are shifted back before pooling, so matching windows show the same characters at
  different absolute positions. Without this the loss can be solved by encoding only the window
  position (no negatives punish it, unlike SeqCLR); in a first run DINO reached loss 0.1 and
  teacher entropy 0.04 after 3 epochs and fine-tuned worse than training from scratch
- instances are the K horizontal windows of a line (same as SeqCLR), not the whole image;
  this follows the idea of character/sequence-level distillation for text (CCD, ICCV 2023)
- two global views, no multi-crop (local crops of a text line cut characters arbitrarily)
- 1024 prototypes instead of 65536
The teacher encoder is used for downstream fine-tuning, as in the paper.
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (N_WINDOWS, DINO_OUT_DIM, DINO_HIDDEN, DINO_BOTTLENECK, DINO_TEACHER_TEMP,
                        DINO_STUDENT_TEMP, DINO_MOMENTUM, DINO_CENTER_MOMENTUM)
from models.vision_transformer import _init_weights
from methods.augment import augment
from methods.common import SSLMethod, window_pool, ink_windows, random_column_shift, unshift_columns


class DINOHead(nn.Module):
    """3-layer MLP -> L2-normalized bottleneck -> weight-normalized prototypes (g fixed to 1)."""
    def __init__(self, in_dim, out_dim=DINO_OUT_DIM, hidden=DINO_HIDDEN, bottleneck=DINO_BOTTLENECK):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.mlp.apply(_init_weights)
        self.last_v = nn.Parameter(torch.randn(out_dim, bottleneck) * 0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x).float(), dim=-1)
        return x @ F.normalize(self.last_v.float(), dim=-1).t()


class DINO(SSLMethod):
    def __init__(self, encoder, total_steps: int, freeze_last_steps: int = 0, n_windows=N_WINDOWS,
                 out_dim=DINO_OUT_DIM, teacher_temp=DINO_TEACHER_TEMP, student_temp=DINO_STUDENT_TEMP,
                 momentum=DINO_MOMENTUM, center_momentum=DINO_CENTER_MOMENTUM):
        super().__init__()
        self.encoder = encoder                         # student
        self.head = DINOHead(encoder.dim, out_dim)
        self.teacher = copy.deepcopy(encoder)
        self.teacher_head = copy.deepcopy(self.head)
        for p in list(self.teacher.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad_(False)
        self.register_buffer("center", torch.zeros(1, out_dim))

        self.K = n_windows
        self.t_temp, self.s_temp = teacher_temp, student_temp
        self.base_m, self.center_m = momentum, center_momentum
        self.total_steps, self.freeze_last_steps = max(1, total_steps), freeze_last_steps

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()            # teacher never uses drop-path
        self.teacher_head.eval()
        return self

    def _windows(self, enc, v, shift=None):
        cols = enc.to_columns(enc(v))
        if shift is not None:
            cols = unshift_columns(cols, shift)
        return window_pool(cols, self.K)

    def _ce(self, t_prob, s_logits):
        return -(t_prob * F.log_softmax(s_logits / self.s_temp, dim=-1)).sum(-1).mean()

    def loss(self, x, step):
        B = x.shape[0]
        valid = ink_windows(x, self.K)
        # view 1 unshifted, view 2 shifted by a random number of columns (undone on the features)
        v1 = augment(x, "strong")
        v2, shift = random_column_shift(augment(x, "strong"), self.encoder.patch[1])
        zero = torch.zeros_like(shift)
        v, sh = torch.cat([v1, v2]), torch.cat([zero, shift])
        with torch.no_grad():
            t = self.teacher_head(self._windows(self.teacher, v, sh))  # [2B, K, out], aligned to x
        s = self.head(self._windows(self.encoder, v, sh))

        t1, t2 = t[:B][valid], t[B:][valid]
        s1, s2 = s[:B][valid], s[B:][valid]
        tp1 = F.softmax((t1 - self.center) / self.t_temp, dim=-1)    # centering + sharpening
        tp2 = F.softmax((t2 - self.center) / self.t_temp, dim=-1)
        loss = 0.5 * (self._ce(tp1, s2) + self._ce(tp2, s1))          # cross-view prediction

        with torch.no_grad():
            self.center.mul_(self.center_m).add_(torch.cat([t1, t2]).mean(0, keepdim=True),
                                                 alpha=1 - self.center_m)
            # collapse monitor: log(out_dim)=6.93 -> uniform collapse, 0 -> one-hot collapse
            ent = -(tp1 * tp1.clamp_min(1e-12).log()).sum(-1).mean()
            # how many different prototypes the teacher uses in this batch (partial-collapse monitor)
            protos = torch.tensor(float(tp1.argmax(-1).unique().numel()))
        return loss, {"loss": loss.detach(), "teacher_entropy": ent, "prototypes": protos,
                      "instances": torch.tensor(float(t1.shape[0]))}

    def after_backward(self, step):
        if step < self.freeze_last_steps:      # DINO freezes the prototypes during the first epoch
            self.head.last_v.grad = None

    @torch.no_grad()
    def after_step(self, step):
        m = 1 - (1 - self.base_m) * (math.cos(math.pi * step / self.total_steps) + 1) / 2
        for s_mod, t_mod in ((self.encoder, self.teacher), (self.head, self.teacher_head)):
            for ps, pt in zip(s_mod.parameters(), t_mod.parameters()):
                pt.mul_(m).add_(ps.detach(), alpha=1 - m)

    def downstream_encoder(self):
        return self.teacher
