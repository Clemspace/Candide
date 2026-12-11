# Train your own period reader

This guide takes a folder of TEI files to a trained and evaluated language model, with
the scripts used for the ModERN models (release `v1.0.0-dh2027`). Each step reads the
previous step's output and writes a record you can inspect. The ModERN corpus itself is
not distributed; the commands below use placeholders.

**What you need.** One GPU with 48 GB of memory (we used an NVIDIA A40), Python 3.10+,
`pip install -r requirements.txt`, and disk space of about three times your corpus.
At our scale (2.9 billion tokens), the generative model trained in 47 hours and the
encoder in 19.5 hours.

Run every command from the repository root with `PYTHONPATH=.`.

## 1. Inventory

One row per TEI file: sub-corpus, path, date, genre, author, title, BnF ark, size, and a
language guess from function words.

```bash
python scripts/inventory_corpus.py --root <TEI_ROOT> \
    --corpora <subcorpus_a> <subcorpus_b> --out <WORK>/inventory --workers 16
```

Read the summary before going further: the share of undated files and of files in other
languages decides how much your period and language policy will remove.

## 2. Extraction

Plain text, one block per outermost paragraph; running titles, notes and page furniture
are skipped.

```bash
python scripts/extract_tei.py --base-dir <TEI_ROOT> --out-dir <WORK>/extracted
```

Check a few files by eye. Two defects we met: verse encoded line by line came out empty,
and an encoding with unclosed tags nested each article in its own metadata.

## 3. Period, language, deduplication, validation set

```bash
python scripts/make_exclude_list.py --inventory <WORK>/inventory/inventory.csv \
    --out <WORK>/exclude.txt --lang fr --min-score 0.6 --horizon 1800
python scripts/dedup_corpus.py --extracted-dir <WORK>/extracted --out-dir <WORK>/dedup \
    --exclude-list <WORK>/exclude.txt --workers 16
```

The exclusion list applies the period and language policy: a file is dropped when it is
not in the target language, when the language guess is weak, or when it is dated after the
horizon; undated files are kept. The sub-corpora, their order of preference and their
weights are set in `SUBCORPORA` at the top of `scripts/prepare_shards.py`; edit it for your
collection (this will become a configuration file after the release). Deduplication
cuts each text into 200-byte windows, keeps a content-defined sample of them, and marks a
file as a near-duplicate when at least 80% of its windows already occur in a file kept
earlier. Files are processed in an order of preference (curated sub-corpora first). Every
decision goes to `dedup_manifest.csv`, with the copy that was kept. The validation set is
drawn from kept files that share at most 2% of their windows with other kept files.

Exact windows find copies of one digitisation. They are unlikely to find the same text transcribed
once and recognised once by OCR: recognition errors break the windows.

## 4. Tokenizer

```bash
python scripts/train_tokenizer.py train --manifest <WORK>/dedup/dedup_manifest.csv \
    --vocab-size 32132 --out <WORK>/tokenizer/tokenizer.json
```

Byte-level, exact round trip: the tokenizer must print back any input unchanged. The
`eval` sub-command compares tokenizers on your text.

## 5. Shards

```bash
python scripts/prepare_shards.py --manifest <WORK>/dedup/dedup_manifest.csv \
    --out-dir <WORK>/shards
```

## 6. Size the model, then train

```bash
python scripts/size_model.py --unique-tokens <N> --gpu-hours <H> --vocab-size 32132
```

Copy a template from `configs/template/`, replace `<YOUR_DATA_DIR>`, and adjust the model
section to the size suggested above.

```bash
# generative model
python ramanujan/training/train_candide18c.py --config configs/my_corpus/decoder.yaml --trial
python ramanujan/training/train_candide18c.py --config configs/my_corpus/decoder.yaml --wandb
# encoder
python ramanujan/training/train_encoder18c.py --config configs/my_corpus/encoder.yaml --wandb
```

`--trial` runs a few steps and checks memory and throughput. One lesson from our runs:
most of the final quality came in the last phase, when the learning rate is brought down;
a longer such phase helped more than more tokens.

## 7. Evaluate

| Question | Script | What it reports |
|---|---|---|
| Does the model read the period better than modern models? | `scripts/score_text.py`, `scripts/bpb_compare.py` | bits per byte on held-out text, any Hugging Face model or a compressor, with paired intervals over documents |
| Does it recite its corpus? | `scripts/memorization_probe.py` | share of passages reproduced word for word, by how often they occur in training; `--tokenizer` writes the passages so you can read what they are (do not publish them if your corpus is closed) |
| Is the benchmark in the corpus? | `scripts/overlap_freem.py` | test passages found in the training text, with positive controls |
| Is the encoder usable? | `scripts/pos_freem.py` | part-of-speech tagging on FreEM-LPM (Early Modern French); adapt the reader for another tagged corpus |

## 8. Share

See `configs/community/README.md`: your configuration, a datasheet of your corpus, and the
measurements above, so that period models can be compared.
