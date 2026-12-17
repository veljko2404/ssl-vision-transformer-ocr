# Self-Supervised Vision Transformers for OCR with ≤ 1M Parameters

Follow-up to the [HFF-CNN-Transformer OCR](https://github.com/veljko2404/hff-ocr-transformer) project. There, the CNN-Transformer (24.5M parameters) and the HFF-CNN-Transformer (25.6M) reach 2.62% and 2.44% test CER. This project asks whether a **Vision Transformer with 30× fewer parameters** can get close when it is first pretrained **without labels**. It also compares the three main families of self-supervised learning (SSL) for Vision Transformers under one protocol.

| | CNN-Transformer | HFF-CNN-Transformer | **Vision Transformer (this work)** |
|---|---|---|---|
| Parameters | 24,500,416 | 25,619,136 | **811,712** |
| Forward GFLOPs / image | 18.93 | 19.25 | **0.71** |
| CTC timesteps | 144 | 144 | 72 |

GFLOPs were counted with `torch.utils.flop_counter` for one 64×288 image. Section 1 of the notebook measures the throughput on your GPU.

---

## 1. Overview of self-supervised learning for Vision Transformers

SSL builds a training signal from the images themselves. An encoder is pretrained on a *pretext task* and then fine-tuned on the downstream task, here CTC text recognition, using few or all labels. For ViTs the field splits into four families:

| Family | Idea | Collapse prevention | Representative methods | Text-recognition variants |
|---|---|---|---|---|
| **Contrastive** | two augmented views of the same instance → close; other instances → far | negatives in the batch / memory queue | SimCLR, MoCo v3 | **SeqCLR** (contrast per sequence window) |
| **Self-distillation (non-contrastive)** | student predicts the output of an EMA teacher on another view | EMA teacher + centering/sharpening or a predictor | BYOL, **DINO**, DINOv2 | CCD (character-level distillation) |
| **Masked image modeling (MIM)** | hide image patches and predict them (pixels or tokens) | not needed (reconstruction target) | BEiT, **MAE**, SimMIM | MaskOCR |
| **Hybrid / other** | MIM + distillation; feature-space prediction; redundancy reduction | mixed | iBOT, I-JEPA, VICReg | DiG (contrastive + MIM) |

Observations from the literature that shaped this project:
- **MIM gives strong fine-tuning results, contrastive/distillation gives stronger frozen (linear-probe) features.** MAE features need fine-tuning. DINO and MoCo v3 features are linearly separable out of the box (He et al. 2022; Caron et al. 2021).
- **Lightweight ViTs behave differently.** For ViT-Tiny-sized models, MAE pretraining still works well, and the methods differ mostly in the lower layers (Wang et al., ICML 2023). Section 6 of the notebook measures this with the attention distance per layer.
- **Text lines are sequences, not objects.** One global embedding per image (SimCLR, DINO) ignores the order of characters. Text-specific methods therefore work per frame or window (SeqCLR) or per character (CCD), and they mask in a way that prevents copying from neighbouring pixels (MaskOCR).

## 2. Implemented methods

One method per family. All three pretrain **the same encoder**. Decoders and projection heads are thrown away afterwards, so they do not count toward the 1M budget.

### MAE: masked image modeling (`methods/mae.py`)
- 75% of the 16×4 patches are hidden. The encoder processes only the 72 visible tokens, and a 2-layer decoder (d=64) predicts the pixels of the hidden patches.
- Loss: MSE on hidden patches against per-patch normalized pixels, $\hat{x} = (x-\mu)/\sqrt{\sigma^2+\epsilon}$.
- Text adaptation: $\epsilon = 10^{-2}$ instead of $10^{-6}$. With the MAE default, nearly constant background patches turn their faint noise into a unit-variance target that cannot be predicted.
- Option `MAE_MASK_MODE="column"` hides whole vertical columns (MaskOCR-style), so the model cannot copy from the patch above or below.

### SeqCLR: contrastive (`methods/seqclr.py`)
- Two strong augmentations of each image. Column features are pooled into **K = 8 horizontal windows**, so each image yields 8 instances (window-to-instance mapping).
- Window *k* of view 1 and window *k* of view 2 form a positive pair. All other windows in the batch are negatives. Loss: SimCLR NT-Xent with τ = 0.1, run through a 2-layer projection head.
- Text adaptation: **windows without ink are removed** from the loss. Empty background windows look the same in every image, so they would act as false negatives. This is the same idea as the low-energy masking in the HFF model.

### DINO: self-distillation (`methods/dino.py`)
- The student ViT learns to match the softmax output of a teacher ViT whose weights are an EMA of the student (momentum 0.996 → 1). There are no negatives.
- Collapse prevention: the teacher's outputs are centered with a running mean (momentum 0.9) and sharpened ($\tau_t$ = 0.04, $\tau_s$ = 0.1).
- Text adaptation: the loss is computed **per window** (same windows and ink mask as SeqCLR), not per image, which follows the sequence/character-level idea of CCD. The method uses two global views without multi-crop and 1024 prototypes. The teacher encoder is the one transferred to OCR.
- Monitor: `teacher_entropy`. ln 1024 = 6.93 means collapse to a uniform output; 0 means collapse to one prototype.

### Shared augmentations (`methods/augment.py`)
All augmentations run on the GPU in batches: small affine transforms (±3°, shear, ±5% scale, ±4 px), contrast, brightness, gamma, blur, noise, and erasing of vertical stripes. Geometry is kept mild so that window *k* still covers roughly the same characters in both views.

## 3. Encoder: Vision Transformer (`models/vision_transformer.py`)

```
input 1×64×288 (pixels / 255)
→ 16×4 patches (Conv2d stride = kernel)      → 4×72 = 288 tokens, d = 128
→ + fixed 2D sin-cos positional embedding     (0 params)
→ 6 × pre-norm Transformer block (4 heads, MLP ratio 2, 2D ALiBi distance bias)
→ LayerNorm → mean over the 4 rows             → 72 timesteps × 128
→ Linear(128 → 64)                             → CTC logits [72, B, 64]
```

| Part | Parameters |
|---|---|
| patch embedding | 8,320 |
| 6 Transformer blocks | 794,880 |
| final LayerNorm | 256 |
| CTC head | 8,256 |
| **total** | **811,712** |

Design choices:
- **16×4 patches** give 72 CTC timesteps, 4 px each. The longest label (12 characters) needs at most 23.
- **2D ALiBi** (`ALIBI=True`): each attention head gets a fixed penalty $-m_h \cdot \text{distance}$ with $m_h$ = 1, ½, ¼, ⅛. This adds a locality prior with no parameters, as CROMA (NeurIPS 2023) does for MAE-pretrained ViTs. It is computed from patch coordinates, so it also works when MAE drops tokens. In a sanity check (memorizing 64 images from scratch), the model with ALiBi left the CTC plateau earlier: train CER 0.06 at step 600, against 0.19 without ALiBi. This is a single run on synthetic data. Set `ALIBI=False` for an ablation.
- Same depth (6) as the Transformer in the CNN models, but d = 128 instead of 512.

## 4. Experimental protocol

1. **Data**: the same 100k synthetic images as the HFF project (`images_generator.ipynb`) and the same seeded 80/10/10 split for every model. `make_splits()` gives exactly `random_split(OCRDataset(...), [...], generator=torch.Generator().manual_seed(42))` from the HFF project.
2. **Pretraining**: MAE for 100 epochs, SeqCLR and DINO for 60, all on the 80k **unlabeled** training images.
3. **Fine-tuning** (CTC, AdamW, warmup and cosine schedule, layer-wise LR decay 0.75 for pretrained encoders) on **1%, 10% and 100%** of the labels (800 / 8,000 / 80,000 images, nested subsets). The baseline is the same Vision Transformer trained from scratch.
4. **Linear probe**: frozen encoder + BatchNorm(affine=False) + Linear CTC head on 100% of the labels. This measures representation quality directly.
5. **Metrics**: test CER (total edit distance / total characters, as in the CNN notebooks), word accuracy, parameters, GFLOPs, throughput. The checkpoint with the best validation CER is tested.
6. **Unsupervised analysis**: MAE reconstructions, PCA of patch tokens shown as RGB, and mean attention distance per layer.

Note: the CNN results in the HFF paper used an unseeded `random_split`, so their test set differs from this one. For a strict comparison, retrain them in the HFF repo with the `generator=` argument above.

## 5. Results

Filled in by `vision_transformer_experiments.ipynb` (`results.csv`).

| Init (Vision Transformer, 0.81M) | CER 1% labels | CER 10% | CER 100% | Linear probe CER |
|---|---|---|---|---|
| scratch | | | | |
| MAE | | | | |
| SeqCLR | | | | |
| DINO | | | | |

## 6. How to run

### Setup
```bash
uv python pin 3.12
uv add torch torchvision numpy pandas pillow matplotlib jupyter
```

### Dataset
The dataset generator comes from the HFF project. Copy these into this repo:
```
images_generator.ipynb
dataset/augmentation.py
dataset/fonts/
dataset/english_words.txt
```
`config.py` here has the same constants as the HFF one, so the generator works unchanged. Fix one bug in it first, the difficulty split: `elif i < medium:` → `elif i < easy + medium:` (otherwise the split is 20/40/40 instead of 20/60/20). Run it once to create `dataset/images/` and `dataset/labels.csv`.

### Experiments
```bash
uv run jupyter notebook   # open vision_transformer_experiments.ipynb
```
Set `QUICK = True` in the first cell for a smoke test, then `QUICK = False` for the full run (GPU, e.g. Colab L4).

Or from the command line:
```bash
uv run python pretrain.py --method mae
uv run python pretrain.py --method seqclr
uv run python pretrain.py --method dino
uv run python finetune.py --init scratch --frac 0.01
uv run python finetune.py --init saved_models/pretrained_mae.pt --frac 0.01
uv run python finetune.py --init saved_models/pretrained_dino.pt --mode linear
```

- The first run caches all images in `dataset/cache/images_u8.npy` (~1.8 GB). Training keeps them on the GPU, with no DataLoader workers.
- bf16 autocast is used on GPUs that support it (L4, A100), fp16 with GradScaler otherwise. On a Mac everything runs on the CPU, which is fine only for `QUICK = True`.
- Pretraining writes a resumable checkpoint every 5 epochs. If Colab disconnects, re-run the same cell. Finished fine-tuning runs are skipped based on `results.csv`.
- All hyperparameters are in `config.py`.

## 7. Files

```
config.py                               constants and hyperparameters
text_utils.py                           text <-> labels, greedy CTC decoding, CER
data.py                                 image cache, seeded split, GPU ImageBank
models/vision_transformer.py            encoder + CTC model, 2D ALiBi, parameter counting
methods/augment.py                      batched GPU augmentations for text lines
methods/common.py                       shared SSL interface, window pooling, ink mask
methods/mae.py                          Masked Autoencoder
methods/seqclr.py                       sequence-level contrastive learning (NT-Xent)
methods/dino.py                         window-level DINO self-distillation
train_utils.py                          LR schedule, AdamW groups with layer-wise decay, AMP
analysis.py                             PCA of tokens, attention distance, GFLOPs, throughput
pretrain.py                             self-supervised pretraining (CLI + function)
finetune.py                             CTC fine-tuning / linear probe (CLI + function)
vision_transformer_experiments.ipynb    full pipeline: pretraining → fine-tuning → results → analysis
```

## References

- Graves et al., *Connectionist Temporal Classification*, ICML 2006
- Chen et al., *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), ICML 2020
- Grill et al., *Bootstrap Your Own Latent* (BYOL), NeurIPS 2020
- Chen, Xie, He, *An Empirical Study of Training Self-Supervised Vision Transformers* (MoCo v3), ICCV 2021
- Caron et al., *Emerging Properties in Self-Supervised Vision Transformers* (DINO), ICCV 2021
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024
- Bao et al., *BEiT: BERT Pre-Training of Image Transformers*, ICLR 2022
- He et al., *Masked Autoencoders Are Scalable Vision Learners* (MAE), CVPR 2022
- Xie et al., *SimMIM: A Simple Framework for Masked Image Modeling*, CVPR 2022
- Zhou et al., *iBOT: Image BERT Pre-Training with Online Tokenizer*, ICLR 2022
- Bardes, Ponce, LeCun, *VICReg*, ICLR 2022
- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR 2023
- Wang et al., *A Closer Look at Self-Supervised Lightweight Vision Transformers*, ICML 2023
- Aberdam et al., *Sequence-to-Sequence Contrastive Learning for Text Recognition* (SeqCLR), CVPR 2021
- Yang et al., *Reading and Writing: Discriminative and Generative Modeling for Self-Supervised Text Recognition* (DiG), ACM MM 2022
- Guan et al., *Self-supervised Character-to-Character Distillation for Text Recognition* (CCD), ICCV 2023
- Lyu et al., *MaskOCR: Text Recognition with Masked Encoder-Decoder Pretraining*, arXiv 2022
- Atienza, *Vision Transformer for Fast and Efficient Scene Text Recognition* (ViTSTR), ICDAR 2021
- Press, Smith, Lewis, *Train Short, Test Long: Attention with Linear Biases* (ALiBi), ICLR 2022
- Fuller, Millard, Green, *CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders*, NeurIPS 2023
