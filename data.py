"""
Data utilities for the self-supervised ViT experiments.

- build_cache(): reads all PNGs once into a uint8 array (~1.8 GB for 100k images)
- make_splits(): seeded 80/10/10 split, identical to
      random_split(ds, [train, val, test], generator=torch.Generator().manual_seed(SPLIT_SEED))
  on the HFF project's OCRDataset, so its CNN baselines can be retrained on exactly the same split
- ImageBank: keeps the whole dataset on the GPU and serves batches without DataLoader
  workers (augmentations also run on the GPU, see methods/augment.py)
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import IMG_H, IMG_W, MIN_LEN, MAX_LEN, DEVICE, SEED, SPLIT_SEED, CACHE_DIR
from text_utils import normalize_text, char2idx


def _read_labels(csv_path) -> pd.DataFrame:
    # keep_default_na=False: random strings such as "NA" or "nan" must stay text, not NaN
    return pd.read_csv(csv_path, keep_default_na=False, na_filter=False, dtype=str)


def build_cache(img_dir="dataset/images", csv_path="dataset/labels.csv", cache_dir=CACHE_DIR,
                workers: int = 8):
    """Applies the same filtering as the HFF project's OCRDataset (same order -> same indices) and caches the images."""
    img_dir, cache_dir = Path(img_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    df = _read_labels(csv_path)
    keep = []
    for fn, tx in zip(df["filename"], df["text"]):
        t = normalize_text(tx)
        if MIN_LEN <= len(t) <= MAX_LEN and (img_dir / fn).exists():
            keep.append((fn, t))

    def load(fn):
        img = Image.open(img_dir / fn).convert("L")
        if img.size != (IMG_W, IMG_H):
            img = img.resize((IMG_W, IMG_H), resample=Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    arr = np.lib.format.open_memmap(cache_dir / "images_u8.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(keep), IMG_H, IMG_W))
    with ThreadPoolExecutor(workers) as ex:
        for i, a in enumerate(ex.map(load, [fn for fn, _ in keep], chunksize=256)):
            arr[i] = a
            if (i + 1) % 20_000 == 0:
                print(f"cached {i + 1}/{len(keep)}")
    arr.flush()
    del arr
    pd.DataFrame(keep, columns=["filename", "text"]).to_csv(cache_dir / "labels.csv", index=False)
    print(f"Cache ready: {len(keep)} images -> {cache_dir}")


def load_cache(cache_dir=CACHE_DIR):
    cache_dir = Path(cache_dir)
    images = np.load(cache_dir / "images_u8.npy", mmap_mode="r")
    texts = _read_labels(cache_dir / "labels.csv")["text"].tolist()
    assert len(images) == len(texts)
    return images, texts


def make_splits(n: int, seed: int = SPLIT_SEED):
    """Returns (train_idx, val_idx, test_idx) as LongTensors; same as random_split with a seeded generator."""
    test_size = int(0.1 * n)
    val_size = int(0.1 * n)
    train_size = n - val_size - test_size
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[:train_size], perm[train_size:train_size + val_size], perm[train_size + val_size:]


def label_subset(train_idx: torch.Tensor, frac: float, seed: int = SEED) -> torch.Tensor:
    """Labeled subset for low-label fine-tuning. Subsets are nested (1% ⊂ 10% ⊂ 100%)."""
    if frac >= 1.0:
        return train_idx
    k = max(1, int(round(len(train_idx) * frac)))
    perm = torch.randperm(len(train_idx), generator=torch.Generator().manual_seed(seed + 1))
    return train_idx[perm[:k]]


class ImageBank:
    """Whole dataset as a uint8 tensor (on the GPU if it fits) + padded CTC targets."""

    def __init__(self, images_u8, texts, device=DEVICE):
        self.device = torch.device(device)
        x = torch.from_numpy(np.array(images_u8, dtype=np.uint8, copy=True))
        try:
            self.x = x.to(self.device)
        except RuntimeError:                     # not enough GPU memory -> keep on CPU
            self.x = x.pin_memory() if self.device.type == "cuda" else x
        self.texts = list(texts)

        targets = torch.zeros(len(texts), MAX_LEN, dtype=torch.long)
        lengths = torch.zeros(len(texts), dtype=torch.long)
        for i, t in enumerate(self.texts):
            ids = [char2idx[c] for c in t]
            targets[i, :len(ids)] = torch.tensor(ids)
            lengths[i] = len(ids)
        self.targets = targets.to(self.device)
        self.lengths = lengths.to(self.device)

    def __len__(self):
        return len(self.texts)

    def images(self, idx: torch.Tensor) -> torch.Tensor:
        """[B, 1, H, W] float in [0, 1] on self.device."""
        x = self.x[idx.to(self.x.device)].to(self.device, non_blocking=True)
        return x.unsqueeze(1).float().div_(255.0)

    def labels(self, idx: torch.Tensor):
        i = idx.to(self.device)
        return self.targets[i], self.lengths[i], [self.texts[j] for j in idx.tolist()]

    @staticmethod
    def iterate(indices: torch.Tensor, batch_size: int, shuffle: bool = False, drop_last: bool = False):
        if shuffle:
            indices = indices[torch.randperm(len(indices))]
        for s in range(0, len(indices), batch_size):
            b = indices[s:s + batch_size]
            if drop_last and len(b) < batch_size:
                break
            yield b

    def infinite(self, indices: torch.Tensor, batch_size: int):
        drop_last = len(indices) >= batch_size
        while True:
            yield from self.iterate(indices, batch_size, shuffle=True, drop_last=drop_last)
