
<h1 align="center">MOSAIC-ASR</h1>

<p align="center">
  <strong>Three-Stage Multilingual Automatic Speech Recognition</strong>
</p>

<p align="center">
  Target-language Continued Pretraining · Auxiliary-language Transfer · Target-domain Fine-tuning
</p>

<p align="center">
  <a href="https://huggingface.co/MUC-HeTong/MOSAIC-ASR"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-FFD21E" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/Backbone-Whisper--large--v3-4285F4" alt="Whisper">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB" alt="Python">
  <img src="https://img.shields.io/badge/Transformers-4.57.3-orange" alt="Transformers">
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#framework">Framework</a> |
  <a href="#model-checkpoint">Model</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#evaluation-samples">Evaluation</a>
</p>

---

## Overview

**MOSAIC-ASR** is a multilingual automatic speech recognition (ASR) model based on Whisper-large-v3, focusing on Tibetan, Traditional-script Mongolian, and Uyghur.

The model incorporates auxiliary-language transfer from Mandarin Chinese, Turkish, and Cyrillic Mongolian through a three-stage training framework.

The current release provides:

- Inference code for the final merged MOSAIC-ASR checkpoint.
- Multilingual evaluation audio and associated metadata.
- Reference transcriptions, model predictions, and CER statistics.
- Instructions for model inference.

Training code is not included in the current release.

## Framework

<p align="center">
  <img src="./images/Framework.png" alt="MOSAIC-ASR Framework" width="100%">
</p>

<p align="center">
  <em>Overview of the three-stage MOSAIC-ASR training framework.</em>
</p>

| Stage | Training Strategy | LoRA Rank |
|:---:|:---|:---:|
| Stage 1 | Target-language Continued Pretraining | 32 |
| Stage 2 | Auxiliary-language Transfer | 32 |
| Stage 3 | Supervision-aware Target-domain Fine-tuning with Balanced Replay | 256 |

All three stages share a frozen Whisper-large-v3 backbone and employ LoRA adaptation.

The final MOSAIC-ASR checkpoint is obtained after the three consecutive training stages.

## Model Checkpoint

| Model | Backbone | Precision | Model Repository |
|:---|:---|:---:|:---:|
| MOSAIC-ASR | Whisper-large-v3 | BF16 | [Hugging Face](https://huggingface.co/MUC-HeTong/MOSAIC-ASR) |

The final merged checkpoint is designated for release through the following Hugging Face repository:

**[MUC-HeTong/MOSAIC-ASR](https://huggingface.co/MUC-HeTong/MOSAIC-ASR)**

> Model weights have been submitted through Pull Request #1 and will be available for inference after the pull request is merged into the main branch.
## Supported Language Codes

| Language | Role | Language Code | Decoder Token |
|:---|:---:|:---:|:---:|
| Tibetan | Target | `bo` | `<\|bo\|>` |
| Traditional-script Mongolian | Target | `mn` | `<\|mn\|>` |
| Uyghur | Target | `ug` | `<\|az\|>` |
| Mandarin Chinese | Auxiliary | `zh` | `<\|zh\|>` |
| Turkish | Auxiliary | `tr` | `<\|tr\|>` |
| Cyrillic Mongolian | Auxiliary | `kk` | `<\|kk\|>` |

**Language token mapping.** Following the original evaluation implementation, Uyghur uses `<|az|>` as a proxy decoder token because the checkpoint does not define `<|ug|>`. Cyrillic Mongolian uses `<|kk|>` as a proxy token. These mappings are implementation conventions rather than linguistic equivalences.

## Installation

Python 3.10 or newer is recommended. The model checkpoint was exported using Transformers 4.57.3.

Run the following commands from the `MOSAIC-ASR` directory.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

Install PyTorch according to your hardware using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

### Inference with a local checkpoint

```bash
python inference.py --audio example.wav --language bo --model ./checkpoints/MOSAIC-ASR
```

Replace the audio path and model directory with your actual local paths.

### Inference with Hugging Face

Once the model weights are available on Hugging Face:

```bash
python inference.py --audio example.wav --language bo --model MUC-HeTong/MOSAIC-ASR
```

### Multilingual inference

```bash
# Tibetan
python inference.py --audio example.wav --language bo --model ./checkpoints/MOSAIC-ASR

# Uyghur
python inference.py --audio example.wav --language ug --model ./checkpoints/MOSAIC-ASR

# Traditional-script Mongolian
python inference.py --audio example.wav --language mn --model ./checkpoints/MOSAIC-ASR
```

For other languages, refer to the supported language code table.

### Device selection

```bash
python inference.py --audio example.wav --language bo --model ./checkpoints/MOSAIC-ASR --device cuda:0
```

Use `--device cpu` for CPU inference.

### Save transcription results

```bash
python inference.py --audio example.wav --language bo --model ./checkpoints/MOSAIC-ASR --output result.txt
```

<details>
<summary><strong>Audio Input and Decoding Details</strong></summary>

<br>

- Audio is converted to mono at 16 kHz.
- Common audio formats supported by `librosa` can be used.
- Each input segment should be no longer than 30 seconds.
- Longer recordings should be segmented before inference.

The decoder prefix is constructed explicitly:

```text
<|startoftranscript|> <|language|> <|transcribe|> <|notimestamps|>
```

Greedy decoding is used consistently with the original evaluation implementation:

| Parameter | Value |
|:---|:---:|
| `num_beams` | 1 |
| `do_sample` | False |
| `max_new_tokens` | 444 |
| `max_target_positions` | 448 |

The maximum generation length accounts for the four-token decoder prefix.

</details>

## Evaluation Samples

The evaluation collection is described in the project documentation as **170 utterances from 17 evaluation subsets**, with 10 utterances per subset.

The evaluation resources include audio samples, reference transcriptions, model predictions, and character error rate (CER) statistics.

### Evaluation Resources

| Resource | Description |
|:---|:---|
| [Part 1](./part1/audio/) | Evaluation audio samples |
| [Part 2](./part2/audio/) | Additional evaluation audio samples |
| [Manifest](./part1/manifest.tsv) | Evaluation sample manifest |
| [Metadata](./part1/metadata.jsonl) | Structured sample-level metadata |
| [Summary](./part1/summary.md) | Evaluation statistics |
| [Documentation](./part1/README.md) | Evaluation data documentation |

The samples are intended for inference demonstrations and preliminary evaluation rather than independent benchmarking on the complete test sets.

## Repository Structure

```text
MOSAIC-ASR/
├── README.md
├── inference.py
├── requirements.txt
├── images/
│   └── Framework.png
├── part1/
│   ├── audio/
│   ├── README.md
│   ├── manifest.tsv
│   ├── metadata.jsonl
│   └── summary.md
└── part2/
    └── audio/
```

## License and Usage

Please refer to the [Hugging Face model repository](https://huggingface.co/MUC-HeTong/MOSAIC-ASR) for model licensing and usage terms.

The evaluation audio remains subject to the applicable terms of its original data sources.
