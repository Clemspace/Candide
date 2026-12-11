#!/usr/bin/env python3
"""
Build the exclusion list of the period and language policy from inventory.csv
(decisions 1.2), for `dedup_corpus.py --exclude-list`.

A file is excluded when its language guess is not the target language, when the
guess is weak (score below --min-score), or when it is dated after --horizon.
Undated files are kept; there is no lower bound.

  python scripts/make_exclude_list.py --inventory <WORK>/inventory/inventory.csv \
      --out <WORK>/exclude.txt                  # ModERN: fr, 0.6, 1800

Writes one file stem per line and prints the count per reason. For ModERN v2g the
list held 19,614 files (results/2026-11-10/data/exclude_v2g.count).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(sys.maxsize)


def reason(row, lang, min_score, horizon):
    if row.get("lang") != lang:
        return "language"
    try:
        if float(row.get("lang_score") or 0) < min_score:
            return "weak_language_score"
    except ValueError:
        return "weak_language_score"
    year = (row.get("year") or "").strip()
    if year:
        try:
            if int(float(year)) > horizon:
                return "after_horizon"
        except ValueError:
            pass
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inventory", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lang", default="fr")
    p.add_argument("--min-score", type=float, default=0.6)
    p.add_argument("--horizon", type=int, default=1800, help="last year kept")
    args = p.parse_args()
    counts, stems = Counter(), []
    for row in csv.DictReader(open(args.inventory, encoding="utf-8")):
        r = reason(row, args.lang, args.min_score, args.horizon)
        if r:
            counts[r] += 1
            stems.append(Path(row["path"]).stem)
    Path(args.out).write_text("\n".join(stems) + "\n", encoding="utf-8")
    print(f"{len(stems)} files excluded:", dict(counts))


if __name__ == "__main__":
    main()
