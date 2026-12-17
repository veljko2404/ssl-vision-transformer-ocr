"""
Self-supervised pretraining of the tiny ViT encoder on unlabeled text-line images.

Usage (from the repository root):
    python pretrain.py --method mae
    python pretrain.py --method seqclr
    python pretrain.py --method dino

Only the images of the training split are used; labels are never read.
Saves saved_models/pretrained_<method>.pt with the encoder to transfer and the loss history.
A resumable <name>.partial.pt is written every PRETRAIN_CKPT_EVERY epochs.
"""
import argparse
import time
from pathlib import Path

import torch

from config import *
from models.vision_transformer import VisionTransformerEncoder, count_params
from methods import MAE, SeqCLR, DINO
from train_utils import lr_at, set_lr, param_groups, amp_setup, autocast

METHODS = ("mae", "seqclr", "dino")


def build_method(name, total_steps, steps_per_epoch):
    if name == "mae":
        return MAE(VisionTransformerEncoder())
    if name == "seqclr":
        return SeqCLR(VisionTransformerEncoder())
    if name == "dino":
        return DINO(VisionTransformerEncoder(drop_path=DINO_DROP_PATH), total_steps=total_steps,
                    freeze_last_steps=DINO_FREEZE_LAST_EPOCHS * steps_per_epoch)
    raise ValueError(f"unknown method {name!r}, choose from {METHODS}")


def pretrain(method_name, bank, train_idx, epochs=None, batch_size=PRETRAIN_BATCH_SIZE, lr=None,
             weight_decay=PRETRAIN_WEIGHT_DECAY, warmup_epochs=PRETRAIN_WARMUP_EPOCHS, out_path=None,
             seed=SEED, max_steps=None, log_every=50, resume=True, verbose=True):
    epochs = epochs or PRETRAIN_EPOCHS[method_name]
    lr = lr or PRETRAIN_LR[method_name]
    out_path = Path(out_path or Path(SAVE_DIR) / f"pretrained_{method_name}.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial.pt")

    torch.manual_seed(seed)
    steps_per_epoch = len(train_idx) // batch_size
    assert steps_per_epoch > 0, "batch_size larger than the training set"
    total = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
    warmup = warmup_epochs * steps_per_epoch
    if warmup > total // 2:
        warmup = max(1, total // 10)

    method = build_method(method_name, total, steps_per_epoch).to(DEVICE)
    trainable = [p for p in method.parameters() if p.requires_grad]
    betas = (0.9, 0.95) if method_name == "mae" else (0.9, 0.999)
    opt = torch.optim.AdamW(param_groups(method, weight_decay), lr=lr, betas=betas)
    amp_dtype, scaler = amp_setup(DEVICE)

    step, start_epoch, history, elapsed = 0, 0, [], 0.0
    if resume and partial.exists():
        ck = torch.load(partial, map_location=DEVICE)
        method.load_state_dict(ck["method_state"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        step, start_epoch, history, elapsed = ck["step"], ck["epoch"], ck["history"], ck["elapsed"]
        print(f"[{method_name}] resumed from epoch {start_epoch}, step {step}")

    if verbose:
        print(f"[{method_name}] encoder params: {count_params(method.downstream_encoder()):,} | "
              f"method params (incl. discarded heads/decoder): {count_params(method):,} | "
              f"steps: {total} ({steps_per_epoch}/epoch) | lr {lr} | amp {amp_dtype}")

    method.train()
    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        if step >= total:
            break
        for idx in bank.iterate(train_idx, batch_size, shuffle=True, drop_last=True):
            if step >= total:
                break
            set_lr(opt, lr_at(step, total, warmup, lr))
            x = bank.images(idx)
            with autocast(amp_dtype):
                loss, logs = method.loss(x, step)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            method.after_backward(step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, PRETRAIN_CLIP)
            scaler.step(opt)
            scaler.update()
            method.after_step(step)

            if step % log_every == 0 or step == total - 1:
                rec = {"step": step, "epoch": epoch, "lr": opt.param_groups[0]["lr"],
                       **{k: float(v) for k, v in logs.items()}}
                history.append(rec)
                if verbose:
                    extra = " | ".join(f"{k}={v:.4f}" for k, v in rec.items() if k not in ("step", "epoch", "lr"))
                    print(f"[{method_name}] ep {epoch + 1}/{epochs} step {step}/{total} | {extra}")
            step += 1

        if (epoch + 1) % PRETRAIN_CKPT_EVERY == 0 and step < total:
            torch.save({"method_state": method.state_dict(), "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "epoch": epoch + 1,
                        "history": history, "elapsed": elapsed + time.time() - t0}, partial)

    train_min = (elapsed + time.time() - t0) / 60
    torch.save({
        "method": method_name,
        "encoder": method.downstream_encoder().state_dict(),
        "method_state": method.state_dict(),
        "history": history,
        "epochs": epochs, "steps": step, "batch_size": batch_size, "lr": lr,
        "train_min": train_min,
    }, out_path)
    if partial.exists():
        partial.unlink()
    if verbose:
        print(f"[{method_name}] done in {train_min:.1f} min -> {out_path}")
    return out_path, history


if __name__ == "__main__":
    from data import build_cache, load_cache, make_splits, ImageBank

    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=PRETRAIN_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()

    if not (Path(CACHE_DIR) / "images_u8.npy").exists():
        build_cache()
    images, texts = load_cache()
    bank = ImageBank(images, texts)
    train_idx, _, _ = make_splits(len(bank))
    pretrain(args.method, bank, train_idx, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
