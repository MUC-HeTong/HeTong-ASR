# MOSAIC-ASR

Inference code for the merged MOSAIC-ASR checkpoint.

- **Model checkpoint:** [shajiu/MOSAIC-ASR](https://huggingface.co/shajiu/MOSAIC-ASR)
- **Model architecture:** `WhisperForConditionalGeneration`
- **Transformers version used by the model export:** `4.57.3`
- **Decoding:** greedy decoding (`num_beams=1`, `do_sample=False`)

> This repository contains inference code only. It does not contain model weights or training code.

## Supported language codes

The inference script exposes the following language codes:

| `--language` | Language | Checkpoint decoder token |
|---|---|---|
| `bo` | Tibetan | `<\|bo\|>` |
| `ug` | Uyghur | `<\|az\|>` |
| `mn` | Mongolian | `<\|mn\|>` |
| `zh` | Chinese | `<\|zh\|>` |
| `tr` | Turkish | `<\|tr\|>` |
| `kk` | Cyrillic Mongolian (proxy token) | `<\|kk\|>` |

**Uyghur token note:** The supplied checkpoint tokenizer/generation configuration does not define `<\|ug\|>`. The project's `eval_fine.py` maps Uyghur to `<\|az\|>`. Accordingly, this inference script accepts `--language ug` and uses the checkpoint token `<\|az\|>`. This mapping follows the supplied project evaluation code.

## Installation

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install PyTorch for your hardware. For a CUDA-enabled GPU, select the matching command from the official [PyTorch installation page](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick start

The first run downloads the model checkpoint from Hugging Face. The model files are several gigabytes.

```bash
python inference.py --audio example.wav --language bo
```

Other examples:

```bash
python inference.py --audio example.wav --language ug
python inference.py --audio example.wav --language mn
python inference.py --audio example.wav --language zh
python inference.py --audio example.wav --language tr
python inference.py --audio example.wav --language kk
```

Choose a device explicitly if needed:

```bash
python inference.py --audio example.wav --language bo --device cuda:0
python inference.py --audio example.wav --language bo --device cpu
```

Save the transcription to a UTF-8 text file:

```bash
python inference.py --audio example.wav --language bo --output result.txt
```

To use a local copy of the checkpoint:

```bash
python inference.py --audio example.wav --language bo --model ./MOSAIC-ASR
```

## Audio input

- Input audio is converted to mono, 16 kHz.
- Common audio formats supported by `librosa` can be used.
- This basic script accepts one audio segment up to 30 seconds long.
- Split longer recordings into segments before running this script.

## Implementation notes

The script constructs the Whisper decoder prefix explicitly:

```text
<|startoftranscript|> <|language|> <|transcribe|> <|notimestamps|>
```

It uses greedy decoding to stay consistent with the supplied evaluation script:

- `num_beams=1`
- `do_sample=False`

The maximum generation length is capped at 444 new tokens because the checkpoint configuration sets `max_target_positions=448` and the decoder prefix uses four tokens.

## Files

```text
MOSAIC-ASR/
├── README.md
├── inference.py
└── requirements.txt
```

## Model and data

## Evaluation Samples

We provide 170 evaluation utterances from 17 evaluation subsets, with 10 utterances per subset.

The evaluation samples, reference transcriptions, model predictions, and CER statistics are available in the [eval_data](./eval_data) directory.

These samples are intended for inference demonstrations and preliminary evaluation rather than independent benchmarking on the full test sets.

For more details, please refer to the [evaluation data README](./eval_data/README.md).
The model checkpoint is hosted separately on Hugging Face:

[https://huggingface.co/shajiu/MOSAIC-ASR](https://huggingface.co/shajiu/MOSAIC-ASR)

Please follow the model owner's license and usage terms on the Hugging Face model page.
