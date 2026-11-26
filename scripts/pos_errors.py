#!/usr/bin/env python3
"""
Compare the tagging errors of two models on the FreEM_LPM test passages.

Reads two <out>.preds.jsonl files written by `pos_freem.py --dump-predictions`
(same test root, same order) and the fine-tuning TSV. Keeps original spelling,
16th-18th c., and drops the passages found in our corpus when --overlap is
given. Reports, for the words only one model gets wrong: how many there are per
century, which share is absent from the fine-tuning text, and the commonest
gold -> predicted confusions and word forms.

  python scripts/pos_errors.py \
      --a results/2026-11-26/pos_probe/final_short.preds.jsonl --a-name candide \
      --b results/2026-11-26/pos_probe/dalembert_short.preds.jsonl --b-name dalembert \
      --train $F/Models/Train_4/training_data/train/pos_full.tsv \
      --overlap results/2026-11-17/overlap_freem.json \
      --out results/2026-11-26/pos_errors.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pos_freem import contaminated, passage_key, read_tsv  # noqa: E402

CENTURIES = ("16", "17", "18")


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def century_of(file):
    return Path(file).parent.name.replace("_orig", "")


def keep(row, excluded):
    return ("original" in row["file"] and century_of(row["file"]) in CENTURIES
            and passage_key(row["file"]) not in excluded)


def describe(rows, train_forms, top=15):
    n = len(rows)
    unseen = sum(r["word"].lower() not in train_forms for r in rows)
    return {
        "errors": n,
        "unseen_in_train_share": unseen / n if n else None,
        "by_century": dict(sorted(Counter(century_of(r["file"]) for r in rows).items())),
        "confusions": [[f"{g}->{p}", c] for (g, p), c in
                       Counter((r["gold"], r["pred"]) for r in rows).most_common(top)],
        "forms": Counter(r["word"] for r in rows).most_common(top),
    }


def compare(a, b, train_forms, excluded):
    if len(a) != len(b):
        raise SystemExit(f"prediction files differ in length: {len(a)} vs {len(b)}")
    pairs = []
    for ra, rb in zip(a, b):
        if (ra["file"], ra["word"], ra["gold"]) != (rb["file"], rb["word"], rb["gold"]):
            raise SystemExit(f"rows not aligned: {ra} / {rb}")
        if keep(ra, excluded):
            pairs.append((ra, rb))
    words = [ra for ra, _ in pairs]
    only_a = [ra for ra, rb in pairs if ra["pred"] != ra["gold"] and rb["pred"] == rb["gold"]]
    only_b = [rb for ra, rb in pairs if rb["pred"] != rb["gold"] and ra["pred"] == ra["gold"]]
    both = [ra for ra, rb in pairs if ra["pred"] != ra["gold"] and rb["pred"] != rb["gold"]]
    net = {c: sum(century_of(r["file"]) == c for r in only_a) - sum(century_of(r["file"]) == c for r in only_b)
           for c in CENTURIES}
    return {
        "words": len(words),
        "unseen_in_train_share_all": sum(r["word"].lower() not in train_forms for r in words) / len(words),
        "accuracy": {"a": 1 - (len(only_a) + len(both)) / len(words),
                     "b": 1 - (len(only_b) + len(both)) / len(words)},
        "only_a": describe(only_a, train_forms),
        "only_b": describe(only_b, train_forms),
        "both": describe(both, train_forms),
        "net_a_minus_b_by_century": net,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--a-name", default="a")
    p.add_argument("--b-name", default="b")
    p.add_argument("--train", required=True)
    p.add_argument("--overlap", default=None)
    p.add_argument("--max-overlap", type=float, default=0.05)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sents, _ = read_tsv(args.train)
    train_forms = {w.lower() for s in sents for w in s.words}
    excluded = contaminated(json.loads(Path(args.overlap).read_text()), args.max_overlap) if args.overlap else set()
    result = {"a": args.a_name, "b": args.b_name, "a_file": args.a, "b_file": args.b,
              "excluded_passages": len(excluded), **compare(load(args.a), load(args.b), train_forms, excluded)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    r = result
    print(f"{r['words']} words | acc {args.a_name} {r['accuracy']['a']:.4f} {args.b_name} {r['accuracy']['b']:.4f}")
    print(f"unseen in train, all words: {r['unseen_in_train_share_all']:.3f}")
    for k, name in (("only_a", args.a_name), ("only_b", args.b_name)):
        d = r[k]
        print(f"{name} only: {d['errors']} errors, unseen {d['unseen_in_train_share']:.3f}, {d['by_century']}")
        print("   ", d["confusions"][:6])
    print("net", args.a_name, "-", args.b_name, "by century:", r["net_a_minus_b_by_century"])


if __name__ == "__main__":
    main()
