# MOSAIC-ASR Evaluation Samples

This directory provides 170 speech evaluation samples from 17 evaluation subsets, with 10 utterances per subset.

## Dataset Composition

| Evaluation group | Subsets | Samples |
|---|---:|---:|
| Tibetan target-domain | 4 | 40 |
| Uyghur target-domain | 4 | 40 |
| Traditional-script Mongolian target-domain | 3 | 30 |
| Pretraining evaluation | 3 | 30 |
| Auxiliary-language evaluation | 3 | 30 |
| **Total** | **17** | **170** |

## Files

- `audio/`: Evaluation audio files in WAV and MP3 formats.
- `metadata.jsonl`: Audio paths, reference transcriptions, model predictions, and evaluation metadata.
- `manifest.tsv`: Tab-separated evaluation manifest.
- `summary.md`: Comparison between sampled and full-subset CERs.

## Metadata Fields

| Field | Description |
|---|---|
| file_name | Relative audio path |
| branch | Evaluation subset identifier |
| branch_zh | Chinese subset description |
| language | Language code |
| language_token | Model language-conditioning token |
| transcription | Reference transcription |
| prediction | Model-generated transcription |
| cer | Utterance-level CER (%) |
| branch_cer | Full-subset CER (%) |

## Model and Inference

Model checkpoint: https://huggingface.co/shajiu/MOSAIC-ASR

Inference code: https://github.com/MUC-HeTong/HeTong-ASR/tree/main/MOSAIC-ASR

Uyghur uses `az` as its proxy language-conditioning token. Cyrillic Mongolian uses `kk` as its proxy token.

Decoding settings:

```python
gen = dict(
    task="transcribe",
    language=language_token,
    max_new_tokens=444,
    num_beams=1,
    do_sample=False
)
```

## Limitations

The samples were selected to approximate the CERs of the corresponding full evaluation subsets. They are intended for inference demonstrations and smoke testing rather than independent benchmarking. Results on these samples should not be interpreted as unbiased estimates of full-test-set performance.

## Data Usage

Users should comply with the original data sources' applicable licenses and usage restrictions.