"""Text <-> CTC label helpers, greedy CTC decoding and Character Error Rate."""
import re
import torch

from config import ALPHABET, ALLOWED

# index 0 is reserved for the CTC blank
char2idx = {c: i + 1 for i, c in enumerate(ALPHABET)}
idx2char = {i + 1: c for i, c in enumerate(ALPHABET)}


def normalize_text(s: str) -> str:
    """Strips, collapses whitespace and removes characters outside the alphabet."""
    s = re.sub(r"\s+", " ", str(s).strip())
    return "".join(ch for ch in s if ch in ALLOWED)


def encode_text(text: str) -> torch.Tensor:
    return torch.tensor([char2idx[c] for c in normalize_text(text)], dtype=torch.long)


def ctc_greedy_decode(logits: torch.Tensor) -> list[str]:
    """[T, B, C] logits -> strings: argmax per timestep, collapse repeats, drop blanks."""
    pred = logits.argmax(dim=-1).detach().cpu().numpy()
    out = []
    for b in range(pred.shape[1]):
        chars, prev = [], None
        for p in pred[:, b].tolist():
            if p != prev and p != 0:
                chars.append(idx2char.get(p, ""))
            prev = p
        out.append("".join(chars))
    return out


def cer(pred: str, gt: str) -> float:
    """Character Error Rate: edit distance / len(ground truth)."""
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    dp = list(range(len(gt) + 1))
    for i, ca in enumerate(pred, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(gt, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1] / len(gt)
