#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MOSAIC-ASR inference script.

Loads the merged MOSAIC-ASR checkpoint from Hugging Face and transcribes
one audio file with greedy decoding.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


DEFAULT_MODEL_ID = "MUC-HeTong/MOSAIC-ASR"
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30.0
MAX_TARGET_POSITIONS = 448
PREFIX_LENGTH = 4  # SOT + language + transcribe + no-timestamps

# Public language codes -> language token used by this checkpoint.
# This checkpoint has no <|ug|> token. The project's eval_fine.py uses
# <|az|> for Uyghur, so "ug" is exposed as an alias for that token.
LANGUAGE_TOKEN = {
    "bo": "bo",  # Tibetan
    "ug": "az",  # Uyghur (checkpoint token alias)
    "mn": "mn",  # Mongolian
    "zh": "zh",  # Chinese
    "tr": "tr",  # Turkish
    "kk": "kk",  # Kazakh
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe one audio file with MOSAIC-ASR."
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Path to an audio file, for example example.wav.",
    )
    parser.add_argument(
        "--language",
        required=True,
        choices=sorted(LANGUAGE_TOKEN),
        help="Language code: bo, ug, mn, zh, tr, or kk.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local model directory (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, cuda, or cuda:0 (default: auto).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_TARGET_POSITIONS - PREFIX_LENGTH,
        help="Maximum generated tokens (default: 444; hard limit: 444).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the transcription as a UTF-8 text file.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "Install a CUDA-enabled PyTorch build or use --device cpu."
        )
    return device


def choose_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_token_id(tokenizer, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise RuntimeError(
            f"Required special token {token!r} was not found in the tokenizer. "
            "Check that all tokenizer files were uploaded to the model repository."
        )
    return int(token_id)


def build_decoder_prefix(tokenizer, language: str) -> torch.Tensor:
    token_language = LANGUAGE_TOKEN[language]
    prefix_tokens = [
        "<|startoftranscript|>",
        f"<|{token_language}|>",
        "<|transcribe|>",
        "<|notimestamps|>",
    ]
    prefix_ids = [get_token_id(tokenizer, token) for token in prefix_tokens]
    return torch.tensor([prefix_ids], dtype=torch.long)


def load_audio(audio_path: Path):
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    # Decode common formats, convert to mono, and resample to 16 kHz.
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty or could not be decoded: {audio_path}")

    max_samples = int(SAMPLE_RATE * MAX_AUDIO_SECONDS)
    if len(audio) > max_samples:
        raise ValueError(
            f"Audio is longer than {MAX_AUDIO_SECONDS:.0f} seconds. "
            "This basic inference script handles one 30-second Whisper segment. "
            "Split longer recordings into segments before running inference."
        )
    return audio


def load_model(model_id: str, device: torch.device):
    dtype = choose_dtype(device)
    print(f"Loading processor: {model_id}", flush=True)
    processor = WhisperProcessor.from_pretrained(model_id)

    print(f"Loading model: {model_id}", flush=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation="sdpa",
    )

    # We supply the complete decoder prefix ourselves so the selected
    # language token is explicit and is not overridden by default forced IDs.
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.suppress_tokens = []
    model.eval()
    model.to(device)

    print(f"Device: {device}; dtype: {dtype}", flush=True)
    return processor, model, dtype


def transcribe(
    audio_path: Path,
    language: str,
    model_id: str,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    processor, model, dtype = load_model(model_id, device)
    audio = load_audio(audio_path)

    inputs = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)
    decoder_input_ids = build_decoder_prefix(
        processor.tokenizer, language
    ).to(device)

    max_allowed = MAX_TARGET_POSITIONS - PREFIX_LENGTH
    max_new_tokens = max(1, min(max_new_tokens, max_allowed))

    with torch.inference_mode():
        generated_ids = model.generate(
            input_features=input_features,
            decoder_input_ids=decoder_input_ids,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            use_cache=False,
        )

    text = processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0].strip()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return text


def main() -> int:
    args = parse_args()
    audio_path = Path(args.audio).expanduser().resolve()
    device = resolve_device(args.device)

    checkpoint_language = LANGUAGE_TOKEN[args.language]
    print(
        f"Language: {args.language} (decoder token: <|{checkpoint_language}|>)",
        flush=True,
    )

    try:
        transcription = transcribe(
            audio_path=audio_path,
            language=args.language,
            model_id=args.model,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nTranscription:")
    print(transcription)

    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(transcription + "\n", encoding="utf-8")
        print(f"\nSaved transcription to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
