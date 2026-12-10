# Voice Emotion Lab

Portuguese **Speech Emotion Recognition (SER)** using **Convolutional Neural Networks (CNNs)** on log-mel spectrograms, evaluated with speaker-independent **Leave-Speakers-Out Cross-Validation** on Brazilian Portuguese (**emoUERJ**) and zero-shot cross-dialect testing on European Portuguese (**EmoProsodyPort**).

## Setup & Method

- **Corpora:** **emoUERJ** (PT-BR, 377 clips, 8 actors, 4 emotions: *anger, happiness, sadness, neutral*) and **EmoProsodyPort** (PT-PT, 228 shared-emotion clips: 122 sentences + 106 pseudosentences, 2 speakers).
- **Audio Pipeline:** 16 kHz mono, 3.0 s window, 64-band log-mel spectrogram (25 ms window, 10 ms hop → `64 × 301`), regularised with SpecAugment and random time shifts.
- **Validation:** 4-fold **Leave-2-Speakers-Out CV** on emoUERJ (zero speaker overlap between train and validation) + zero-shot evaluation on EmoProsodyPort.
- **Models (CNNs only):**
  - **Dilated CNN** (`1.03M` params): 6 residual blocks with temporal dilations `1–2–4–8–16–32` (~1.27 s receptive field, no temporal pooling).
  - **Scratch CNN** (`1.17M` params): 4 blocks of `2×(Conv 3×3 + BN + ReLU) + MaxPool 2×2` (`32→64→128→256`) + GAP + linear head.
  - **ResNet-18 (Transfer)** (`11.18M` params, `8.40M` fine-tuned): ImageNet-pretrained backbone on 3-channel spectrograms with `layer4` + linear head fine-tuned.

## Results (UAR — Chance = `25.0%`)

| CNN Model | Parameters | PT-BR UAR (`emoUERJ`, 4-fold) | PT-PT UAR (`EmoProsodyPort`, zero-shot) | PT-PT Sentences | PT-PT Pseudosentences |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dilated CNN** | 1.03M | **78.7%** (± 9.0%) | **66.7%** | **66.3%** | 66.7% |
| **Scratch CNN** | 1.17M | **76.9%** (± 7.6%) | **64.2%** | 61.0% | **67.7%** |
| **ResNet-18 (Transfer)** | 11.18M (8.40M fine-tuned) | **71.4%** (± 5.2%) | **57.4%** | 54.6% | 60.7% |

![Dilated CNN — PT-BR Confusion Matrix](artifacts/plots/confusion_dilated_cnn.png)
![Dilated CNN — PT-PT Cross-Dialect Confusion Matrix](artifacts/plots/cross_confusion_dilated_cnn.png)

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/).

```powershell
# Install dependencies
uv sync

# Download emoUERJ (PT-BR) and EmoProsodyPort (PT-PT)
uv run python scripts/download_data.py

# Train & evaluate all 3 CNNs (4-fold Leave-Speakers-Out CV)
uv run python scripts/train.py

# Run zero-shot PT-BR -> PT-PT cross-dialect evaluation
uv run python scripts/cross_eval.py

# Run local web app at http://127.0.0.1:8000
.\run_local.ps1
```
