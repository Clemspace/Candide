---
language: [fr]
license: mit
library_name: candide
tags: [historical, early-modern-french, digital-humanities, fill-mask, encoder]
---

# CandideEncoder: a bidirectional model of French print bounded at 1800

A 135.6M-parameter encoder (ModernBERT-base architecture, 22 layers, QK-norm) trained to
restore masked words on the same corpus and tokenizer as the generative model: French
print dated in or before 1800 from the ERC ModERN collections (closed, not distributed).
3.41B tokens, 19.5 hours on one NVIDIA A40.

## Evaluation: part-of-speech tagging of Early Modern French

FreEM-LPM (Gabay et al. 2022), original spelling, test passages found in our corpus
excluded; mean word accuracy over 3 fine-tuning seeds.

| Model | 16th c. | 17th c. | 18th c. | mean (3 epochs, 3e-5) | mean (published protocol) |
|---|---|---|---|---|---|
| this encoder, no pretraining | | | | 88.25 | 84.48 |
| CamemBERT-base | | | | 94.07 | 93.10 |
| D'AlemBERT | 93.7 | 96.8 | 96.8 | 95.73 | 95.83 |
| **this encoder** | 92.8 | 95.9 | **97.0** | 95.23 | 94.76 |

Level with D'AlemBERT on the eighteenth century, behind on the sixteenth and seventeenth,
where our corpus is thin: the words only this encoder mistags are mostly early forms
absent from the fine-tuning data. Tokenizers are not the cause (both split period words
alike).

## What it is a model of

French print before 1800 as the ModERN collections hold it: mostly eighteenth-century
periodicals, much of them OCR'd, recognition errors included. See the generative model's
card and the companion paper for the traces of the archive.

## Intended uses

Fine-tuning for tagging, classification and span detection on period French (for
instance anecdotes or text reuse in the press), and as a period-aware alternative to
modern French encoders.

## Files

| File | Content |
|---|---|
| `model.safetensors` | weights (float32), no optimizer state, no pickled code |
| `config.json` | model configuration, read by `load_encoder` in the Candide repository |
| `tokenizer.json` | byte-level tokenizer, 32,132 entries, shared by both models |
| `release.json` | provenance: source checkpoint and its sha256, training step, code commit; the export was checked to give the same logits as the training checkpoint |

## Loading

```bash
git clone --branch v1.0.0-dh2027 https://github.com/Clemspace/Candide && cd Candide
pip install -r requirements.txt safetensors huggingface_hub
huggingface-cli download Clemspace/CandideEncoder --local-dir release/encoder
```
```python
from scripts.export_release import load_encoder
model = load_encoder("release/encoder")
```

## Citation

Castellon, de Jurquet, Roe. *Cultivating Our Corpus: Candide, a Language Model of
French Bounded at 1800* (submitted to DH2027); the companion paper *The Best of All Possible Corpora? What a Language Model of French Learns from Its Archive* (submitted to DH2027); and the software release, https://github.com/Clemspace/Candide (`v1.0.0-dh2027`, `CITATION.cff`).
