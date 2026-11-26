#!/usr/bin/env python3
"""
How many subwords each tokenizer needs per word of the FreEM_LPM test passages, by century.

A word split into many pieces is one the tokenizer rarely saw whole: the measure
shows where a model's vocabulary covers a period's spelling. Words are encoded
as pos_freem.py encodes them (each with a leading space, inside running text).

  python scripts/tokenizer_fragmentation.py --test-root ~/data/FreEMlpm/Data_outOfDomain \
      --tokenizer candide=/data/pretrain_candide/tokenizer_v2g/tokenizer.json \
      --tokenizer dalembert=hf:pjox/dalembert --tokenizer camembert=hf:almanach/camembert-base \
      --out results/2026-11-26/tokenizer_fragmentation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pos_freem as pf  # noqa: E402


def encoder(spec: str):
    """A function words -> pieces per word, for a tokenizer.json path or hf:<name>."""
    if spec.startswith("hf:"):
        from transformers import AutoTokenizer
        name = spec[3:]
        try:
            tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
        except TypeError:
            tok = AutoTokenizer.from_pretrained(name)

        def enc(words):
            e = tok(list(words), add_special_tokens=False, is_split_into_words=True)
            return [len(p) for p in pf.group_by_word(e["input_ids"], e.word_ids(), len(words), tok.unk_token_id)]
        return enc
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(spec)

    def enc(words):
        texts = [(" " if i else "") + w for i, w in enumerate(words)]
        return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]
    return enc


def century_key(group: str) -> str:
    spelling = "original" if "original" in group else "normalised"
    return f"{spelling}/{Path(group).name.replace('_orig', '')}"


def measure(test_root, encoders: dict) -> dict:
    stats = {name: defaultdict(lambda: [0, 0, 0]) for name in encoders}   # words, pieces, words with 3+
    for group, files in pf.test_groups(test_root).items():
        key = century_key(group)
        for f in files:
            sents, _ = pf.read_tsv(f)
            for s in sents:
                for name, enc in encoders.items():
                    n = enc(s.words)
                    st = stats[name][key]
                    st[0] += len(n)
                    st[1] += sum(n)
                    st[2] += sum(1 for x in n if x >= 3)
    return {name: {k: {"words": w, "pieces_per_word": p / w, "share_3plus": t / w}
                   for k, (w, p, t) in sorted(d.items())} for name, d in stats.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--tokenizer", action="append", required=True, help="name=path/to/tokenizer.json or name=hf:<hub name>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    encs = {t.split("=", 1)[0]: encoder(t.split("=", 1)[1]) for t in a.tokenizer}
    r = measure(a.test_root, encs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    keys = sorted(next(iter(r.values())))
    print(f"{'century':16s} " + " ".join(f"{n:>22s}" for n in r))
    for k in keys:
        print(f"{k:16s} " + " ".join(f"{r[n][k]['pieces_per_word']:10.2f} {100 * r[n][k]['share_3plus']:9.1f}%  " for n in r))
    print("(pieces per word, share of words in 3+ pieces)")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
