"""Tests for scripts/make_exclude_list.py (period and language policy, decisions 1.2)."""
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("mel", SCRIPTS / "make_exclude_list.py")
mel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mel)


def r(lang="fr", score="0.9", year="1750"):
    return {"lang": lang, "lang_score": score, "year": year, "path": "/x/a.xml"}


def test_policy():
    assert mel.reason(r(), "fr", 0.6, 1800) is None
    assert mel.reason(r(year=""), "fr", 0.6, 1800) is None            # undated kept
    assert mel.reason(r(year="1800"), "fr", 0.6, 1800) is None        # horizon inclusive
    assert mel.reason(r(year="1801"), "fr", 0.6, 1800) == "after_horizon"
    assert mel.reason(r(lang="en"), "fr", 0.6, 1800) == "language"
    assert mel.reason(r(score="0.5"), "fr", 0.6, 1800) == "weak_language_score"
    assert mel.reason(r(year="1500"), "fr", 0.6, 1800) is None        # no lower bound
