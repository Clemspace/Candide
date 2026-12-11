"""Tests for scripts/ocr_pairs.py (claim D pair builder)."""
import csv
import importlib.util
import random
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("ocr_pairs", SCRIPTS / "ocr_pairs.py")
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)

WORDS = "le roi la cour de france esprit des loix monsieur histoire nature raison peuple siecle".split()


def texts(seed=1, n=1500):
    rng = random.Random(seed)
    cur = " ".join(rng.choice(WORDS) + str(rng.randint(0, 60)) for _ in range(n))
    ocr = "".join(rng.choice("il1") if rng.random() < 0.02 else c for c in cur)
    return cur, "Notice. " + ocr


def test_align_finds_similar_not_identical():
    cur, ocr = texts()
    found = op.align(cur, ocr, 120, 5, 0.8, 0.995, random.Random(0))
    assert len(found) == 5
    for a, b, r in found:
        assert a in cur and b in ocr and a != b and 0.8 <= r < 0.995


def test_identical_text_gives_no_pair():
    cur, _ = texts()
    assert op.align(cur, cur, 120, 5, 0.8, 0.995, random.Random(0)) == []


def test_file_pairs_sets(tmp_path):
    m = tmp_path / "m.csv"
    head = ["priority", "subcorpus", "path", "n_chars", "n_windows", "intra_dup",
            "containment", "duplicate_of", "shared", "decision", "split"]
    rows = [
        ["0", "modern_canon", "/c/val.txt", "1", "1", "0", "0", "", "0", "keep", "val"],
        ["1", "modern_canon", "/c/tr.txt", "1", "1", "0", "0", "", "0.1", "keep", "train"],
        ["2", "modern_merged", "/m/bpt6k1.txt", "1", "1", "0", "0.9", "/c/val.txt", "0", "near_dup", ""],
        ["3", "modern_press", "/p/x.txt", "1", "1", "0", "0.9", "/c/tr.txt", "0", "near_dup", ""],
        ["4", "modern_merged", "/m/ecco.txt", "1", "1", "0", "0.9", "/c/tr.txt", "0", "near_dup", ""],
        ["5", "modern_press", "/p/y.txt", "1", "1", "0", "0.9", "/p/x.txt", "0", "near_dup", ""],
    ]
    with open(m, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    got = sorted((c["path"], o["path"], s) for c, o, s in
                 op.file_pairs(m, {"modern_canon"}, {"modern_press"}, r"bpt6k"))
    assert got == [("/c/tr.txt", "/p/x.txt", "train"), ("/c/val.txt", "/m/bpt6k1.txt", "val")]


def _write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def test_inventory_mode_end_to_end(tmp_path):
    import json
    import subprocess
    import sys
    cur, ocr = texts(seed=3)
    ext = tmp_path / "extracted"
    (ext / "modern_canon").mkdir(parents=True)
    (ext / "modern_archive").mkdir(parents=True)
    (ext / "modern_canon" / "voltaire_candide.txt").write_text(cur, encoding="utf-8")
    (ext / "modern_archive" / "bpt6k99.txt").write_text(ocr, encoding="utf-8")       # never selected
    (ext / "modern_archive" / "other.txt").write_text(texts(seed=4)[1], encoding="utf-8")
    inv = tmp_path / "inventory.csv"
    _write_csv(inv, ["corpus", "source", "path", "date", "year", "genre", "author", "title", "ark"], [
        ["modern_canon", "", "/tei/canon/voltaire_candide.xml", "1759", "1759", "", "Voltaire (1694-1778)",
         "Candide, ou l'Optimisme", ""],
        ["modern_archive", "", "/tei/archive/bpt6k99.xml", "1759", "1759", "", "VOLTAIRE",
         "Candide ou l'optimisme, traduit de l'allemand", ""],
        ["modern_archive", "", "/tei/archive/other.xml", "1760", "1760", "", "Voltaire", "Zadig", ""],
    ])
    man = tmp_path / "m.csv"
    _write_csv(man, ["priority", "subcorpus", "path", "n_chars", "n_windows", "intra_dup", "containment",
                     "duplicate_of", "shared", "decision", "split"], [
        ["0", "modern_canon", str(ext / "modern_canon" / "voltaire_candide.txt"), "1", "1", "0", "0", "",
         "0", "keep", "val"]])
    out = tmp_path / "o" / "pairs"
    subprocess.run([sys.executable, str(SCRIPTS / "ocr_pairs.py"), "--manifest", str(man),
                    "--inventory", str(inv), "--extracted-dir", str(ext), "--out", str(out)],
                   check=True, capture_output=True)
    stats = json.loads((tmp_path / "o" / "pairs.stats.json").read_text())
    assert stats["candidates"] == 1                     # Zadig is not a title match
    assert stats["passages"] == {"val-unseen": 5}
    rows = [json.loads(l) for l in (tmp_path / "o" / "pairs.val-unseen.jsonl").read_text().splitlines()]
    assert all(r["a"] in cur and r["b"] in ocr for r in rows)
