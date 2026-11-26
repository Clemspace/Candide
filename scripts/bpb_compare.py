#!/usr/bin/env python3
"""
Compare models scored by score_text.py on the same documents: bits per byte per group
and paired bootstrap intervals of the difference to a reference model.

Reads the <out>.docs.jsonl files of score_text.py (one line per document, with
nll_nats, n_bytes and the test-set metadata). Groups: all, each sub-corpus, each
century. A group's bits per byte is total bits over total bytes, as score_text.py
computes it. The difference to the reference is resampled over documents (paired:
the same documents for both models), 2,000 resamples.

Usage:
  python scripts/bpb_compare.py --ref candide_b48k \
      --model candide_b48k=results/2026-11-25/bpb_candide_b48k_val.docs.jsonl \
      --model croissant=results/2026-11-25/bpb_croissant_base_val.docs.jsonl ... \
      --out results/2026-11-25/bpb_compare_val.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

LN2 = math.log(2)


def load(path) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d
    return out


def bpb(docs: dict, ids) -> float:
    bits = sum(docs[i]["nll_nats"] / LN2 for i in ids)
    return bits / sum(docs[i]["n_bytes"] for i in ids)


def groups_of(docs: dict, ids) -> dict:
    g = defaultdict(list)
    for i in ids:
        g["all"].append(i)
        g[f"subcorpus/{docs[i].get('subcorpus')}"].append(i)
        g[f"century/{docs[i].get('century')}"].append(i)
    return dict(g)


def paired_ci(a: dict, b: dict, ids, n_boot: int, seed: int):
    """95% interval of bpb(a) - bpb(b) over documents resampled with replacement."""
    rng = random.Random(seed)
    ids = list(ids)
    diffs = sorted(bpb(a, s) - bpb(b, s) for s in ([rng.choice(ids) for _ in ids] for _ in range(n_boot)))
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


def compare(models: dict, ref: str, n_boot: int = 2000, seed: int = 0) -> dict:
    common = set.intersection(*(set(d) for d in models.values()))
    groups = groups_of(models[ref], sorted(common))
    out = {"reference": ref, "documents": len(common), "groups": {}}
    for g, ids in sorted(groups.items()):
        row = {"documents": len(ids), "bytes": sum(models[ref][i]["n_bytes"] for i in ids),
               "bpb": {m: bpb(d, ids) for m, d in models.items()}, "minus_ref": {}}
        for m, d in models.items():
            if m == ref:
                continue
            lo, hi = paired_ci(d, models[ref], ids, n_boot, seed) if len(ids) > 1 else (None, None)
            row["minus_ref"][m] = {
                "diff": bpb(d, ids) - bpb(models[ref], ids), "ci95": [lo, hi],
                "docs_worse": sum(d[i]["bits_per_byte"] > models[ref][i]["bits_per_byte"] for i in ids)}
        out["groups"][g] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=path/to/x.docs.jsonl")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    models = {s.split("=", 1)[0]: load(s.split("=", 1)[1]) for s in a.model}
    r = compare(models, a.ref, a.boot)
    Path(a.out).write_text(json.dumps(r, indent=1))
    names = list(models)
    print(f"{'group':28s} {'docs':>5s} " + " ".join(f"{n:>14s}" for n in names))
    for g, row in r["groups"].items():
        print(f"{g:28s} {row['documents']:5d} " + " ".join(f"{row['bpb'][n]:14.3f}" for n in names))
    for m, v in r["groups"]["all"]["minus_ref"].items():
        print(f"{m} - {a.ref}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}], "
              f"worse on {v['docs_worse']}/{r['documents']} documents")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
