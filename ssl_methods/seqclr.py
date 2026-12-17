"""
Sequence-level contrastive learning (SeqCLR, Aberdam et al., CVPR 2021) with the
SimCLR NT-Xent loss (Chen et al., ICML 2020).

Instead of one embedding per image (SimCLR), each image is split into K horizontal
windows ("window-to-instance" mapping). Window k of view 1 and window k of view 2 form a
positive pair; every other window in the batch (other images and other positions in the
same image) is a negative. Windows without ink are dropped (see common.ink_windows).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_ssl import N_WINDOWS, SEQCLR_HIDDEN, SEQCLR_PROJ_DIM, SEQCLR_TEMP
from ssl_methods.augment import augment
from ssl_methods.common import SSLMethod, window_pool, ink_windows


def nt_xent(z1, z2, temperature):
    """SimCLR loss for M positive pairs (z1[i], z2[i]); 2M-2 negatives per anchor."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    M = z1.shape[0]
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(M, 2 * M), torch.arange(0, M)]).to(z.device)
    loss = F.cross_entropy(sim, targets)
    acc = (sim.argmax(dim=1) == targets).float().mean()   # how often the positive is the top match
    return loss, acc


class SeqCLR(SSLMethod):
    def __init__(self, encoder, n_windows=N_WINDOWS, hidden=SEQCLR_HIDDEN, out_dim=SEQCLR_PROJ_DIM,
                 temperature=SEQCLR_TEMP):
        super().__init__()
        self.encoder = encoder
        self.K, self.temperature = n_windows, temperature
        d = encoder.dim
        # projection head (discarded after pretraining)
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden),
                                  nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))

    def loss(self, x, step):
        B = x.shape[0]
        valid = ink_windows(x, self.K)                                   # [B, K]
        v = torch.cat([augment(x, "strong"), augment(x, "strong")])      # both views in one pass
        w = window_pool(self.encoder.to_columns(self.encoder(v)), self.K)  # [2B, K, d]
        w1, w2 = w[:B][valid], w[B:][valid]                              # [M, d] each
        z = self.proj(torch.cat([w1, w2]))
        M = w1.shape[0]
        loss, acc = nt_xent(z[:M], z[M:], self.temperature)
        return loss, {"loss": loss.detach(), "pos_acc": acc, "instances": torch.tensor(float(M))}
