"""
Supervised CTC fine-tuning / linear probing of the tiny ViT, with or without SSL initialization.

Usage:
    python finetune.py --init scratch --frac 1.0
    python finetune.py --init saved_models/pretrained_mae.pt --frac 0.01
    python finetune.py --init saved_models/pretrained_dino.pt --mode linear

mode="full"   : all weights trained, layer-wise LR decay for pretrained encoders
mode="linear" : frozen encoder, only BatchNorm(affine=False) + Linear CTC head (representation quality)
The checkpoint with the lowest validation CER is evaluated on the test split.
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

from config import *
from models.vision_transformer import VisionTransformerEncoder, VisionTransformerOCR, count_params
from text_utils import ctc_greedy_decode, cer
from data import label_subset
from methods.augment import augment
from train_utils import lr_at, set_lr, param_groups, amp_setup, autocast, fmt_time

ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)


def _ctc(logits, targets, lengths):
    log_probs = logits.float().log_softmax(dim=-1)          # [T, B, C]
    T, B, _ = log_probs.shape
    input_lens = torch.full((B,), T, dtype=torch.long, device=log_probs.device)
    return ctc_loss(log_probs, targets, input_lens, lengths)


@torch.no_grad()
def evaluate(model, bank, indices, batch_size=512, amp_dtype=None):
    """Returns CTC loss, CER (total edit distance / total characters, as in the CNN notebooks) and word accuracy."""
    model.eval()
    tot_loss, tot_err, tot_chars, correct, n = 0.0, 0.0, 0, 0, 0
    for idx in bank.iterate(indices, batch_size):
        x = bank.images(idx)
        targets, lengths, texts = bank.labels(idx)
        with autocast(amp_dtype):
            logits = model(x)
        tot_loss += _ctc(logits, targets, lengths).item() * len(texts)
        for p, gt in zip(ctc_greedy_decode(logits.float()), texts):
            tot_err += cer(p, gt) * len(gt)
            tot_chars += len(gt)
            correct += int(p == gt)
        n += len(texts)
    return {"loss": tot_loss / n, "cer": tot_err / max(1, tot_chars), "word_acc": correct / n}


def finetune(bank, splits, init=None, init_name=None, label_frac=1.0, mode="full", steps=None,
             batch_size=FT_BATCH_SIZE, lr=None, llrd=None, eval_every=FT_EVAL_EVERY, seed=SEED,
             save_path=None, verbose=True):
    assert mode in ("full", "linear")
    train_idx, val_idx, test_idx = splits
    linear = mode == "linear"
    torch.manual_seed(seed)

    encoder = VisionTransformerEncoder(drop_path=0.0 if linear else FT_DROP_PATH)
    if init is not None:
        ck = torch.load(init, map_location="cpu")
        encoder.load_state_dict(ck["encoder"])
        init_name = init_name or ck.get("method", Path(init).stem)
    init_name = init_name or "scratch"
    model = VisionTransformerOCR(encoder, NUM_CLASSES, linear_probe=linear).to(DEVICE)

    pretrained = init is not None
    llrd = llrd if llrd is not None else (FT_LLRD if pretrained and not linear else 1.0)
    lr = lr or (LP_LR if linear else FT_LR)
    steps = steps or (LP_STEPS if linear else FT_STEPS.get(label_frac, FT_STEPS[1.0]))
    wd = 0.0 if linear else FT_WEIGHT_DECAY
    warmup = min(FT_WARMUP_STEPS, max(1, steps // 10))

    lab_idx = label_subset(train_idx, label_frac, seed)
    opt = torch.optim.AdamW(param_groups(model, wd, llrd, DEPTH), lr=lr)
    amp_dtype, scaler = amp_setup(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    sampler = bank.infinite(lab_idx, batch_size)

    title = f"{init_name.upper()} │ {'linear probe' if linear else 'fine-tune'} │ {label_frac:.0%} labels ({len(lab_idx):,} imgs)"
    if verbose:
        print(f"\n{'═' * 78}\n {title}")
        print(f" trainable {count_params(model, True):,} / {count_params(model):,} params │ {steps} steps │ "
              f"lr {lr:g} │ llrd {llrd:g} │ amp: {str(amp_dtype).replace('torch.', '')}\n{'═' * 78}")

    best = {"cer": float("inf"), "step": 0}
    best_state, history = None, []
    loss_sum, loss_n = 0.0, 0
    t0 = time.time()
    model.train()
    for step in range(steps):
        set_lr(opt, lr_at(step, steps, warmup, lr))
        idx = next(sampler)
        x = augment(bank.images(idx), "light")
        targets, lengths, _ = bank.labels(idx)
        with autocast(amp_dtype):
            logits = model(x)
        loss = _ctc(logits, targets, lengths)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, FT_CLIP)
        scaler.step(opt)
        scaler.update()
        loss_sum, loss_n = loss_sum + loss.detach(), loss_n + 1

        if (step + 1) % eval_every == 0 or step + 1 == steps:
            train_loss = float(loss_sum) / loss_n
            loss_sum, loss_n = 0.0, 0
            val = evaluate(model, bank, val_idx, amp_dtype=amp_dtype)
            history.append({"step": step + 1, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}})
            improved = val["cer"] < best["cer"]
            if improved:
                best = {"cer": val["cer"], "step": step + 1}
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                el = time.time() - t0
                eta = el / (step + 1) * (steps - step - 1)
                print(f" step {step + 1:5d}/{steps} │ train_loss {train_loss:7.4f} │ val_loss {val['loss']:7.4f} │ "
                      f"val_CER {val['cer'] * 100:6.2f}% │ val_word_acc {val['word_acc'] * 100:5.1f}% │ "
                      f"{'★ best' if improved else '      '} │ elapsed {fmt_time(el)} │ ETA {fmt_time(eta)}", flush=True)
            model.train()

    train_min = (time.time() - t0) / 60
    model.load_state_dict(best_state)
    test = evaluate(model, bank, test_idx, amp_dtype=amp_dtype)
    result = {
        "init": init_name, "mode": mode, "label_frac": label_frac, "n_labeled": len(lab_idx),
        "params": count_params(model), "steps": steps,
        "best_val_cer": best["cer"], "best_step": best["step"],
        "test_cer": test["cer"], "test_word_acc": test["word_acc"], "test_loss": test["loss"],
        "train_min": train_min,
    }
    if verbose:
        print(f"{'─' * 78}\n TEST  CER {test['cer'] * 100:.2f}%  │  word acc {test['word_acc'] * 100:.1f}%  │  "
              f"best val step {best['step']}  │  {fmt_time(train_min * 60)}\n")
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "result": result, "history": history,
                    "alphabet": ALPHABET, "img_w": IMG_W, "img_h": IMG_H}, save_path)
    return result, history


if __name__ == "__main__":
    from data import build_cache, load_cache, make_splits, ImageBank

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="scratch", help="'scratch' or path to an pretrained_<method>.pt checkpoint")
    ap.add_argument("--frac", type=float, default=1.0, choices=LABEL_FRACTIONS)
    ap.add_argument("--mode", choices=("full", "linear"), default="full")
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    if not (Path(CACHE_DIR) / "images_u8.npy").exists():
        build_cache()
    images, texts = load_cache()
    bank = ImageBank(images, texts)
    splits = make_splits(len(bank))
    init = None if args.init == "scratch" else args.init
    name = "scratch" if init is None else Path(init).stem.replace("pretrained_", "")
    finetune(bank, splits, init=init, init_name=name, label_frac=args.frac, mode=args.mode, steps=args.steps,
             save_path=Path(SAVE_DIR) / f"vision_transformer_{name}_{args.mode}_{args.frac:g}.pt")
