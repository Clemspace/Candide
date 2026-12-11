---
language: [fr]
license: mit
library_name: candide
tags: [historical, early-modern-french, digital-humanities, base-model]
---

# CandideDecoder: a generative model of French print bounded at 1800

A 224.3M-parameter generative language model trained from scratch on French print dated
in or before 1800, from the collections of the ERC ModERN project. Base model: it
continues text; it is not tuned to follow instructions or to converse.

**What it is a model of.** Not "eighteenth-century French" in general, but French print
before 1800 as the ModERN collections hold it and as their sources digitised it: mostly
eighteenth-century periodicals, much of them OCR'd; canonical literature, dictionaries,
pamphlets, correspondence and the *Encyclopédie*. The sixteenth and seventeenth
centuries are thin, verse is under-represented. Read its output as evidence about that
archive, not as the voice of a period.

## Training

- Corpus: 2.89B unique tokens, deduplicated at document level; dated in or before 1800,
  undated files kept; French only. The corpus is closed and not distributed.
- Tokenizer: byte-level, 32,132 entries, exact round trip (long s and period spellings kept).
- Model: 29-layer transformer, width 768, context 1,024 tokens, QK-norm; trained in
  47 hours on one NVIDIA A40. Released checkpoint: the 48k branch (decisions 4.11).
- Code, configs and the full decision log: https://github.com/Clemspace/Candide
  (release `v1.0.0-dh2027`).

## Evaluation

Bits per byte on 515 held-out files of period French (lower is better):

| Model | bits per byte |
|---|---|
| xz (compressor) | 2.70 |
| GPT-fr small (124M) | 2.183 |
| CroissantLLM Base (1.3B) | 1.507 |
| **this model** | **1.171** |

Memorisation: given 64 tokens of context, the model reproduces word for word none of 600
sampled passages seen fewer than ten times in training. It does reproduce text repeated
very often in the corpus, and that text is apparatus, not literature: 35 of the 36
passages seen 100+ times are the English notice Google Books places at the front of its
scans; others are page-number runs and subscription and privilege notices.

## Known traces of the archive

- OCR conventions in generated text: digits where footnote calls stood, "i" for "1",
  spaces before punctuation.
- A modern English text (the Google Books notice) inside a corpus bounded at 1800.
- Coherent at low temperature; incoherent above about 0.5.

## Intended uses

Scoring and comparing period texts (how expected a passage, a reading or a spelling is
under French print before 1800), locating unexpected words (misreadings, neologisms,
anachronisms), and as a base for fine-tuning on period tasks. Generation is offered as
illustration only.

## Files

| File | Content |
|---|---|
| `model.safetensors` | weights (float32), no optimizer state, no pickled code |
| `config.json` | model configuration, read by `load_decoder` in the Candide repository |
| `tokenizer.json` | byte-level tokenizer, 32,132 entries, shared by both models |
| `release.json` | provenance: source checkpoint and its sha256, training step, code commit; the export was checked to give the same logits as the training checkpoint |

## Loading

```bash
git clone --branch v1.0.0-dh2027 https://github.com/Clemspace/Candide && cd Candide
pip install -r requirements.txt safetensors huggingface_hub
huggingface-cli download Clemspace/CandideDecoder --local-dir release/decoder
```
```python
from scripts.export_release import load_decoder
from tokenizers import Tokenizer
model = load_decoder("release/decoder")
tok = Tokenizer.from_file("release/decoder/tokenizer.json")
```

## Citation

Castellon, de Jurquet, Roe. *Cultivating Our Corpus: Candide, a Language Model of
French Bounded at 1800* (submitted to DH2027); the companion paper *The Best of All Possible Corpora? What a Language Model of French Learns from Its Archive* (submitted to DH2027); and the software release, https://github.com/Clemspace/Candide (`v1.0.0-dh2027`, `CITATION.cff`).
