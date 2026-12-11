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

Update 2026-11-26 15:00: the manifest yielded no curated/OCR link at all. The likely
cause: its windows are exact 200-byte hashes, and recognition errors every few dozen
characters break nearly all of them, so a curated text and its OCR rarely reach 80%
containment (the dry run prints the link table that checks this).
`--inventory` therefore finds candidate pairs from the TEI metadata instead (same
BnF ark, or same author and a similar title), and the anchor alignment below
confirms them. Exposure is then read from the manifest for each side and pairs are
written per exposure: <out>.<curated state>-<ocr state>.jsonl, a state being
train, val or unseen (near_dup, excluded, or not selected).

Passages are aligned with word 4-gram anchors that occur once in each file, and
kept when the two versions are similar but not identical
(--min-ratio <= difflib ratio < --max-ratio).

The output holds closed-corpus text: write it outside the repository and do not
commit it. Only the score summaries go to results/.

  python scripts/ocr_pairs.py --manifest /data/pretrain_candide/dedup_v2g/dedup_manifest.csv \
      --inventory <inventory.csv> --out /data/pretrain_candide/claimD/pairs --dry-run
  python scripts/ocr_pairs.py ... (same, without --dry-run)
  python scripts/score_text.py --model candide ... \
      --pairs /data/pretrain_candide/claimD/pairs.val-unseen.jsonl --out results/<day>/ocr_pairs/candide_val-unseen
"""
import argparse
import csv
import difflib
import json
import random
import re
import sys
import unicodedata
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


def fold(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower().replace("ſ", "s")


def author_key(a):
    return {w for w in re.findall(r"[a-z]{4,}", fold(a))}


def title_words(t):
    return {w for w in re.findall(r"[a-z]{3,}", fold(t).replace("u", "v").replace("j", "i"))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def state(row):
    if row is None or row["decision"] != "keep":
        return "unseen"
    return row["split"] or "train"


def inventory_pairs(inventory, manifest, curated, ocr, ocr_pattern, min_title=0.5):
    """(curated_inv, ocr_inv, cur_manifest_row, ocr_manifest_row, how) from TEI metadata."""
    man = {}
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
        man[(r["subcorpus"], Path(r["path"]).stem)] = r
    inv = list(csv.DictReader(open(inventory, encoding="utf-8")))
    for r in inv:
        r["subcorpus"] = r["corpus"]
        r["_kind"] = kind(r, curated, ocr, ocr_pattern)
        r["_man"] = man.get((r["corpus"], Path(r["path"]).stem))
    cur = [r for r in inv if r["_kind"] == "curated"]
    oc = [r for r in inv if r["_kind"] == "ocr"]
    by_ark, by_author = {}, {}
    for r in oc:
        if r.get("ark"):
            by_ark.setdefault(r["ark"].strip(), []).append(r)
        for a in author_key(r.get("author")):
            by_author.setdefault(a, []).append(r)
    out, seen = [], set()
    for c in cur:
        cands = [(o, "ark") for o in by_ark.get((c.get("ark") or "").strip(), [])] if c.get("ark") else []
        tw = title_words(c.get("title"))
        for a in author_key(c.get("author")):
            for o in by_author.get(a, []):
                if jaccard(tw, title_words(o.get("title"))) >= min_title:
                    cands.append((o, "author+title"))
        for o, how in cands:
            if (c["path"], o["path"]) in seen:
                continue
            seen.add((c["path"], o["path"]))
            out.append((c, o, c["_man"], o["_man"], how))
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


def text_path(inv_row, man_row, extracted_dir):
    if man_row is not None:
        return Path(man_row["path"])
    return Path(extracted_dir) / inv_row["corpus"] / (Path(inv_row["path"]).stem + ".txt")


def link_table(manifest):
    """near_dup links by (sub-corpus, sub-corpus of the file it duplicates)."""
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    sub = {r["path"]: r["subcorpus"] for r in rows}
    return Counter((r["subcorpus"], sub.get(r["duplicate_of"], "?")) for r in rows
                   if r["decision"] == "near_dup")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--inventory", default=None, help="inventory.csv: find pairs from TEI metadata")
    p.add_argument("--extracted-dir", default="/data/pretrain_candide/extracted_v1f",
                   help="for files the manifest does not list (never selected)")
    p.add_argument("--out", required=True, help="output prefix, outside the repository")
    p.add_argument("--curated", default="modern_canon")
    p.add_argument("--ocr", default="modern_archive,modern_press")
    p.add_argument("--ocr-pattern", default=r"bpt6k", help="regex on the path marking OCR files of any sub-corpus")
    p.add_argument("--min-title", type=float, default=0.5, help="title word Jaccard for author matches")
    p.add_argument("--words", type=int, default=120, help="passage length in words")
    p.add_argument("--per-file", type=int, default=5)
    p.add_argument("--min-ratio", type=float, default=0.80)
    p.add_argument("--max-ratio", type=float, default=0.995)
    p.add_argument("--max-per-set", type=int, default=2000, help="passages per exposure set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    curated, ocr = set(args.curated.split(",")), set(args.ocr.split(","))
    print("near_dup links (sub-corpus -> sub-corpus of the kept copy):")
    for k, v in sorted(link_table(args.manifest).items()):
        print("  ", *k, v)

    if args.inventory:
        cands = inventory_pairs(args.inventory, args.manifest, curated, ocr, args.ocr_pattern, args.min_title)
        jobs = [(text_path(c, mc, args.extracted_dir), text_path(o, mo, args.extracted_dir),
                 f"{state(mc)}-{state(mo)}", c["corpus"], o["corpus"], how)
                for c, o, mc, mo, how in cands]
    else:
        jobs = [(Path(c["path"]), Path(o["path"]), f"{state(c)}-{state(o)}", c["subcorpus"], o["subcorpus"], "manifest")
                for c, o, _ in file_pairs(args.manifest, curated, ocr, args.ocr_pattern)]
    counts = Counter((j[2], j[3], j[4], j[5]) for j in jobs)
    print("candidate file pairs (exposure curated-ocr, curated sub-corpus, OCR sub-corpus, found by):")
    for k, v in sorted(counts.items()):
        print("  ", *k, v)
    if args.dry_run:
        return

    rng = random.Random(args.seed)
    rng.shuffle(jobs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writers, ratios, confirmed, missing = {}, {}, Counter(), 0
    for a_path, b_path, exposure, c_sub, o_sub, how in jobs:
        if len(ratios.get(exposure, [])) >= args.max_per_set:
            continue
        try:
            a_text = a_path.read_text(encoding="utf-8", errors="replace")
            b_text = b_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            missing += 1
            continue
        found = align(a_text, b_text, args.words, args.per_file, args.min_ratio, args.max_ratio, rng)
        if not found:
            continue
        confirmed[(exposure, how)] += 1
        if exposure not in writers:
            writers[exposure] = open(f"{args.out}.{exposure}.jsonl", "w", encoding="utf-8")
            ratios[exposure] = []
        for j, (a, b, r) in enumerate(found):
            writers[exposure].write(json.dumps({
                "id": f"{a_path.stem}|{b_path.stem}|{j}", "a": a, "b": b, "ratio": round(r, 4),
                "curated": c_sub, "ocr": o_sub, "found_by": how}, ensure_ascii=False) + "\n")
            ratios[exposure].append(r)
    for f in writers.values():
        f.close()
    if missing > 0.01 * max(1, len(jobs)):
        print(f"WARNING: {missing} of {len(jobs)} candidate pairs had an unreadable file")
    stats = {"params": vars(args), "candidates": len(jobs), "unreadable": missing,
             "confirmed_file_pairs": {f"{e} {h}": n for (e, h), n in sorted(confirmed.items())},
             "passages": {e: len(r) for e, r in ratios.items()},
             "ratio_mean": {e: round(sum(r) / len(r), 4) for e, r in ratios.items() if r}}
    Path(f"{args.out}.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("candidates", "unreadable", "confirmed_file_pairs",
                                             "passages", "ratio_mean")}, indent=1))


if __name__ == "__main__":
    main()
