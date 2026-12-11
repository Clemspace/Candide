# Candide: language models of French bounded at 1800

[![Generative model](https://img.shields.io/badge/%F0%9F%A4%97-CandideDecoder-yellow)](https://huggingface.co/Clemspace/CandideDecoder)
[![Encoder](https://img.shields.io/badge/%F0%9F%A4%97-CandideEncoder-yellow)](https://huggingface.co/Clemspace/CandideEncoder)
[![Release](https://img.shields.io/github/v/tag/Clemspace/Candide?filter=*dh2027&label=release)](https://github.com/Clemspace/Candide/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Candide is a pair of language models of French trained only on print dated in or before
1800, from the collections of the ERC ModERN project (Sorbonne Université, École Normale
Supérieure, University of Oxford), and the open pipeline that produced them.

A model trained this way has read nothing printed after 1800. It is an instrument for
reading the period: it measures how expected a passage, a reading or a spelling is under
French print before 1800, and it carries the traces of the archive it was trained on, which
the companion paper reads back as evidence about that archive.

- **A generative model** (224M parameters), released as a base model.
- **An encoder** (136M parameters, ModernBERT architecture), for tagging and classifying
  period text.
- **The pipeline**, from a folder of TEI files to a trained and evaluated model on one GPU:
  [docs/train_your_own.md](docs/train_your_own.md).
- **Tools to question the models**: a scorer for any text and any model, and a browser probe.
- **The record**: every decision, prediction and number of the project, in
  [docs/decisions.md](docs/decisions.md) and the result files under `results/`.

The training corpus is closed and is not distributed.

## Results at a glance

Bits per byte on 515 held-out files of French print before 1800 (lower is better):

| Model | Parameters | Bits per byte |
|---|---|---|
| xz (compressor) | | 2.70 |
| GPT-fr small | 124M | 2.183 |
| CroissantLLM Base | 1.3B | 1.507 |
| **Candide** | 224M | **1.171** |

Part-of-speech tagging of Early Modern French (FreEM-LPM, original spelling, test passages
found in our corpus excluded, 3 seeds): the encoder is level with D'AlemBERT on the
eighteenth century (97.0 against 96.8), behind it on the sixteenth and seventeenth, where
our corpus is thin, and ahead of CamemBERT overall (95.23 against 94.07).

Given 64 tokens of context, the generative model reproduces none of 600 training passages
seen fewer than ten times. What it can recite is apparatus repeated across the corpus: the
notice Google Books puts at the front of its scans, page numbers, subscription and privilege
notices.

## Try it online

The probe runs as a public demo, with nothing to install:
**https://huggingface.co/spaces/Clemspace/CandideProbe** (shared CPU: generation is slow;
for long texts or your own checkpoints, run it locally as below).

## Quick start

```bash
git clone --branch v1.0.2-dh2027 https://github.com/Clemspace/Candide && cd Candide
pip install -r requirements.txt safetensors huggingface_hub
huggingface-cli download Clemspace/CandideDecoder --local-dir release/CandideDecoder
```

Question the model in your browser: each word of a passage is shaded by how surprising the
model found it, with the words it expected instead; readings can be compared side by side.

```bash
PYTHONPATH=. python -m candide_probe --runs release/     # then open http://127.0.0.1:7860
```

Score your own texts, under the released model and a modern one:

```bash
PYTHONPATH=. python scripts/score_text.py --model candide --checkpoint release/CandideDecoder \
    --files my_texts/*.txt --out results/mine/candide
PYTHONPATH=. python scripts/score_text.py --model hf:croissantllm/CroissantLLMBase \
    --files my_texts/*.txt --out results/mine/croissant
```

From Python:

```python
from scripts.export_release import load_decoder, load_encoder
model = load_decoder("release/CandideDecoder")
```

## Train a period model on your own corpus, and share it

The pipeline is meant for other collections, languages and periods: see
[docs/train_your_own.md](docs/train_your_own.md) and the templates in `configs/template/`.
Historical language models are now trained for several languages, each measured in its own
way. Teams who train one with this pipeline are invited to share their configuration, a
datasheet of their corpus and the same measurements, so that period models can be compared:
[configs/community/README.md](configs/community/README.md).

## Where things are

| Path | What it holds |
|---|---|
| `scripts/` | the pipeline (inventory, extraction, deduplication, tokenizer, shards), evaluations and release tools |
| `ramanujan/training/train_candide18c.py`, `train_encoder18c.py` | training of the generative model and the encoder |
| `configs/full/` | the configurations of the released models; `configs/template/` to start your own |
| `candide_probe/` | the browser probe |
| `docs/decisions.md` | the dated decision log: every choice, prediction and result |
| `docs/model_cards/` | the Hugging Face model cards |
| `results/` | result files behind every number in the papers |
| `tests/` | tests of the pipeline, evaluations, probe and release tools |

Other directories (`ramanujan/flow`, `ramanujan/foundation`, `demo-llama`, the CLI) belong
to the research framework this project grew out of, documented in
[docs/framework.md](docs/framework.md); they are not needed for the models above.

## Papers

Submitted to DH2027 (Galway), by Clément Castellon, Martial de Jurquet and Glenn Roe:

- *Cultivating Our Corpus: Candide, a Language Model of French Bounded at 1800*
- *The Best of All Possible Corpora? What a Language Model of French Learns from Its Archive*

`v1.0.0-dh2027` is the code freeze cited in the papers; `v1.0.1-dh2027` adds the probe on
the released weights, `v1.0.2-dh2027` its public demo.

## Licence and citation

Code and model weights: MIT. Please cite the release (`CITATION.cff`, "Cite this
repository" on GitHub) and the papers.
