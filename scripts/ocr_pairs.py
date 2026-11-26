#!/usr/bin/env python3
"""
Build curated/OCR passage pairs from the deduplication manifest (claim D).

The manifest marks a file `near_dup` when most of its windows occur in an earlier
file, and names that file in `duplicate_of`. Where one side is a curated
transcription and the other OCR, both carry the same text, and a model of period
print should find the curated passage more likely. No annotation is needed.

Confound, and how it is handled: the curated file is usually the one kept, so the
model trained on it, while its OCR twin was removed. Validation files are chosen
among kept files that share at most 2% of their windows with other *kept* files,
so a validation file can still have a removed OCR twin. Pairs are therefore
written in two sets:
  <out>.val.jsonl    curated side in the validation split: neither side trained on
  <out>.train.jsonl  curated side in training: the model has read it (reported apart)

Passages are aligned with word 4-gram anchors that occur once in each file, and
kept when the two versions are similar but not identical
(--min-ratio <= difflib ratio < --max-ratio).

The output holds closed-corpus text: write it outside the repository and do not
commit it. Only the score summaries go to results/.

  python scripts/ocr_pairs.py --manifest /data/pretrain_candide/dedup_v2g/dedup_manifest.csv \
      --out /data/pretrain_candide/claimD/pairs --dry-run      # file pairs per set, no reading
  python scripts/ocr_pairs.py --manifest ... --out /data/pretrain_candide/claimD/pairs
  python scripts/score_text.py --model candide ... --pairs /data/pretrain_candide/claimD/pairs.val.jsonl \
      --out results/2026-11-26/ocr_pairs/candide_val
"""
import argparse
import csv
import difflib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"\w+", re.UNICODE)
csv.field_size_limit(sys.maxsize)


def kind(row, curated, ocr, ocr_pattern):
    if row["subcorpus"] in curated:
        return "curated"
    if row["subcorpus"] in ocr or (ocr_pattern and re.search(ocr_pattern, row["path"])):
        return "ocr"
    return None


def file_pairs(manifest, curated, ocr, ocr_pattern):
    """(curated_row, ocr_row, set) for near-duplicate links between a curated and an OCR file."""
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    by_path = {r["path"]: r for r in rows}
    out = []
    for r in rows:
        if r["decision"] != "near_dup" or not r["duplicate_of"]:
            continue
        other = by_path.get(r["duplicate_of"])
        if other is None:
            continue
        k1, k2 = kind(r, curated, ocr, ocr_pattern), kind(other, curated, ocr, ocr_pattern)
        if {k1, k2} != {"curated", "ocr"}:
            continue
        cur, oc = (r, other) if k1 == "curated" else (other, r)
        # the trained-on side is the kept one; a near_dup file was never trained on
        if cur["decision"] == "keep":
            split = cur["split"] or "train"
        else:
            split = "unseen"          # curated removed, OCR kept: rare, kept apart
        out.append((cur, oc, split))
    return out


def tokens(text):
    return [(m.group().lower(), m.start(), m.end()) for m in WORD.finditer(text)]


def unique_grams(toks, n=4):
    c = Counter(tuple(t[0] for t in toks[i:i + n]) for i in range(len(toks) - n + 1))
    return {g: i for i in range(len(toks) - n + 1)
            if c[g := tuple(t[0] for t in toks[i:i + n])] == 1}


def align(cur_text, ocr_text, n_words, max_passages, min_ratio, max_ratio, rng, min_anchors=5):
    """Aligned (curated, ocr, ratio) passages of about n_words words."""
    ct, ot = tokens(cur_text), tokens(ocr_text)
    if len(ct) < n_words or len(ot) < n_words:
        return []
    o_index = unique_grams(ot)
    c_index = unique_grams(ct)
    starts = list(range(0, len(ct) - n_words, n_words))
    rng.shuffle(starts)
    found = []
    for s in starts:
        offsets = Counter()
        for i in range(s, s + n_words - 3):
            g = tuple(t[0] for t in ct[i:i + 4])
            if g in c_index and g in o_index:
                offsets[o_index[g] - i] += 1
        if sum(offsets.values()) < min_anchors:
            continue
        off, hits = offsets.most_common(1)[0]
        if hits < 0.5 * sum(offsets.values()):
            continue
        # OCR span: words matched by anchors at the edges, then cut at the same word count
        o0, o1 = s + off, s + off + n_words - 1
        if o0 < 0 or o1 >= len(ot):
            continue
        a = cur_text[ct[s][1]:ct[s + n_words - 1][2]]
        b = ocr_text[ot[o0][1]:ot[o1][2]]
        ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        if min_ratio <= ratio < max_ratio:
            found.append((a, b, ratio))
        if len(found) >= max_passages:
            break
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True, help="output prefix, outside the repository")
    p.add_argument("--curated", default="modern_canon")
    p.add_argument("--ocr", default="modern_archive,modern_press")
    p.add_argument("--ocr-pattern", default=r"bpt6k", help="regex on the path marking OCR files of any sub-corpus")
    p.add_argument("--words", type=int, default=120, help="passage length in words")
    p.add_argument("--per-file", type=int, default=5)
    p.add_argument("--min-ratio", type=float, default=0.80)
    p.add_argument("--max-ratio", type=float, default=0.995)
    p.add_argument("--max-train-pairs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    curated, ocr = set(args.curated.split(",")), set(args.ocr.split(","))
    pairs = file_pairs(args.manifest, curated, ocr, args.ocr_pattern)
    counts = Counter((s, c["subcorpus"], o["subcorpus"]) for c, o, s in pairs)
    print("file pairs (set, curated sub-corpus, OCR sub-corpus):")
    for k, v in sorted(counts.items()):
        print("  ", *k, v)
    if args.dry_run:
        return

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = {"params": vars(args), "file_pairs": {}, "passages": {}, "ratio_mean": {}}
    writers = {s: open(f"{args.out}.{s}.jsonl", "w", encoding="utf-8") for s in ("val", "train", "unseen")}
    ratios = {s: [] for s in writers}
    for cur, oc, split in pairs:
        if split == "train" and len(ratios["train"]) >= args.max_train_pairs:
            continue
        try:
            a_text = Path(cur["path"]).read_text(encoding="utf-8", errors="replace")
            b_text = Path(oc["path"]).read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            raise SystemExit(f"cannot read a manifest file ({e}); run where the extracted text is")
        stats["file_pairs"][split] = stats["file_pairs"].get(split, 0) + 1
        for j, (a, b, r) in enumerate(align(a_text, b_text, args.words, args.per_file,
                                            args.min_ratio, args.max_ratio, rng)):
            writers[split].write(json.dumps({
                "id": f"{Path(cur['path']).stem}|{Path(oc['path']).stem}|{j}", "a": a, "b": b,
                "ratio": round(r, 4), "curated": cur["subcorpus"], "ocr": oc["subcorpus"]},
                ensure_ascii=False) + "\n")
            ratios[split].append(r)
    for f in writers.values():
        f.close()
    for s, rs in ratios.items():
        stats["passages"][s] = len(rs)
        stats["ratio_mean"][s] = round(sum(rs) / len(rs), 4) if rs else None
    Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("file_pairs", "passages", "ratio_mean")}))


if __name__ == "__main__":
    main()
