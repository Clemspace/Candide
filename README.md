# Candide: language models of French bounded at 1800

Candide is a pair of language models of French trained only on print dated in or before
1800, from the collections of the ERC ModERN project (Sorbonne Université, ENS, University
of Oxford), and the open pipeline that produced them.

- **A generative model** (224M parameters): reads period French with fewer bits per byte
  than modern French models up to ten times its size, and is released as a base model.
- **An encoder** (136M parameters, ModernBERT architecture): for tagging and
  classification of period text.
- **The pipeline**: from a folder of TEI files to a trained and evaluated model on one GPU.
  See [docs/train_your_own.md](docs/train_your_own.md).
- **Tools to question the models**: a scorer for any text and any model
  (`scripts/score_text.py`) and a browser probe (`candide_probe/`).
- **A record**: every decision, prediction and number of the project is traced in
  [docs/decisions.md](docs/decisions.md) and the result files under `results/`.

The training corpus is closed and is not distributed. What it contains, and how it shaped
the models, is documented in the companion paper and in `docs/decisions.md`.

## Release `v1.0.0-dh2027`

This release is the code freeze for two papers submitted to DH2027 (Galway):

- *Cultivating Our Corpus: Candide, a Language Model of French Bounded at 1800*
- *The Best of All Possible Corpora? What a Language Model of French Learns from Its Archive*

| Model | Hugging Face | Parameters | Training |
|---|---|---|---|
| Generative | [Clemspace/CandideDecoder](https://huggingface.co/Clemspace/CandideDecoder) | 224.3M | 2.9B unique tokens, 47 h on one A40 |
| Encoder | [Clemspace/CandideEncoder](https://huggingface.co/Clemspace/CandideEncoder) | 135.6M | 3.41B tokens, 19.5 h on one A40 |

Archived at Zenodo: the DOI is given on the GitHub release page and in `CITATION.cff` once minted.

## Quick start

```bash
git clone --branch v1.0.0-dh2027 https://github.com/Clemspace/Candide && cd Candide
pip install -r requirements.txt safetensors huggingface_hub
huggingface-cli download Clemspace/CandideDecoder --local-dir release/decoder
```
```python
from scripts.export_release import load_decoder
model = load_decoder("release/decoder")      # weights, config and tokenizer.json in release/decoder
```
Bits per byte of your own texts under the released model and a modern one:
```bash
PYTHONPATH=. python scripts/score_text.py --model candide --checkpoint release/decoder \
    --files my_texts/*.txt --out results/mine/candide
PYTHONPATH=. python scripts/score_text.py --model hf:croissantllm/CroissantLLMBase \
    --files my_texts/*.txt --out results/mine/croissant
```

## Question the model in your browser

The probe shades each word of a passage by how surprising the model found it, lists the
words it expected instead, compares readings, and shows its attention and logit lens:

```bash
PYTHONPATH=. python -m candide_probe --runs release/     # after the download above
```

Then open http://127.0.0.1:7860. See [candide_probe/README.md](candide_probe/README.md).

## Train a period model on your own corpus, and share it

The pipeline is meant for other collections, languages and periods. Teams who train a
model with it are invited to contribute their configuration, a datasheet of their corpus
and the standard measurements: see [configs/community/README.md](configs/community/README.md).

## Licence and citation

Code and model weights: MIT (see `LICENSE`). Please cite the release
(`CITATION.cff`) and the papers.

The framework documentation that preceded this release (architectures, sparse layers) is
in [docs/framework.md](docs/framework.md).
