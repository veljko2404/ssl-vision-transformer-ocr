"""
Configuration for the self-supervised Vision Transformer extension.

Dataset constants (image size, alphabet, label lengths, device) are imported from
config.py, so the data pipeline is identical to the CNN-Transformer and
HFF-CNN-Transformer experiments.
"""
import torch

IMG_W, IMG_H = 288, 64 # images width and height
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "
NUM_CLASSES = len(ALPHABET) + 1 # vocabulary size + CTC blank token
MIN_LEN = 2 # minimum text length

MAX_LEN = 12 # maximum text length

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
SPLIT_SEED = 42            # fixed 80/10/10 split, identical for every model in this project
CACHE_DIR = "dataset/cache"
SAVE_DIR = "saved_models"

# ── Tiny ViT encoder (~0.81M params with the CTC head) ─────────────────────
PATCH = (16, 4)            # (h, w) -> grid 4 x 72 = 288 tokens -> 72 CTC timesteps
EMBED_DIM = 128
DEPTH = 6                  # same depth as the Transformer in the CNN models, d=128 instead of 512
HEADS = 4                  # 32 dims per head
MLP_RATIO = 2.0
ALIBI = True               # 2D distance bias in attention (locality prior, 0 params), see models/vit_ocr.py
MAX_PARAMS = 1_000_000     # budget; a warning is raised if the OCR model exceeds it

# ── Self-supervised pretraining (shared) ───────────────────────────────────
SSL_BATCH_SIZE = 256
SSL_WEIGHT_DECAY = 0.05
SSL_WARMUP_EPOCHS = 5
SSL_EPOCHS = {"mae": 100, "seqclr": 60, "dino": 60}
SSL_LR = {"mae": 1.5e-3, "seqclr": 1e-3, "dino": 5e-4}
SSL_CLIP = 3.0
SSL_CKPT_EVERY = 5         # epochs between resumable checkpoints (Colab disconnects)

# MAE (masked image modeling)
MAE_MASK_RATIO = 0.75
MAE_MASK_MODE = "random"   # "random" = patch-wise, "column" = whole vertical columns (no vertical leakage)
MAE_DEC_DIM = 64           # decoder is discarded after pretraining (not part of the 1M budget)
MAE_DEC_DEPTH = 2
MAE_DEC_HEADS = 4
MAE_NORM_PIX_EPS = 1e-2    # MAE uses 1e-6; a larger eps stops background noise from being
                           # amplified into a unit-variance (unpredictable) target

# Sequence-level instances for SeqCLR and DINO
N_WINDOWS = 8              # each image -> 8 horizontal windows of 36 px (9 CTC columns each)

# SeqCLR (contrastive)
SEQCLR_HIDDEN = 512
SEQCLR_PROJ_DIM = 128
SEQCLR_TEMP = 0.1

# DINO (self-distillation)
DINO_OUT_DIM = 1024
DINO_HIDDEN = 512
DINO_BOTTLENECK = 128
DINO_TEACHER_TEMP = 0.04
DINO_STUDENT_TEMP = 0.1
DINO_MOMENTUM = 0.996      # teacher EMA momentum, cosine-increased to 1.0
DINO_CENTER_MOMENTUM = 0.9
DINO_FREEZE_LAST_EPOCHS = 1
DINO_DROP_PATH = 0.1       # student only

# ── Supervised fine-tuning / evaluation ────────────────────────────────────
LABEL_FRACTIONS = [0.01, 0.1, 1.0]
FT_BATCH_SIZE = 256
FT_LR = 1e-3
FT_WEIGHT_DECAY = 0.05
FT_LLRD = 0.75             # layer-wise LR decay for pretrained encoders (1.0 = off, used for scratch)
FT_DROP_PATH = 0.1
FT_WARMUP_STEPS = 500
FT_STEPS = {1.0: 10_000, 0.1: 4_000, 0.01: 2_000}   # ~32 / 128 / 640 epochs of labeled data
FT_EVAL_EVERY = 500
FT_CLIP = 5.0

# Linear probe: frozen encoder + BatchNorm(affine=False) + Linear CTC head
LP_LR = 3e-3
LP_STEPS = 4_000
