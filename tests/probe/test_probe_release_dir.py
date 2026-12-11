"""The probe lists and loads a released model directory (scripts/export_release.py output)."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("export_release", REPO / "scripts" / "export_release.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def _release(tmp_path, kind="decoder"):
    from safetensors.torch import save_model
    T = er._decoder_module()
    cfg = dataclasses.asdict(T.ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                                           d_ff=64, max_seq_len=16, dropout=0.0, qk_norm=True))
    model = er.decoder_from_config(cfg).eval()
    d = tmp_path / "TinyDecoder"
    d.mkdir()
    save_model(model, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "release.json").write_text(json.dumps({"kind": kind, "step": 123}))
    (d / "tokenizer.json").write_text("{}")
    return model, d


def test_registry_loads_release_dir(tmp_path):
    from candide_probe.checkpoints import Registry, release_tokenizer
    model, d = _release(tmp_path)
    reg = Registry([tmp_path], device="cpu")
    assert [r.id for r in reg.refs()] == ["TinyDecoder/release"]
    assert release_tokenizer([tmp_path]) == d.resolve() / "tokenizer.json"
    loaded = reg.get("TinyDecoder/release")
    assert loaded.meta["step"] == 123 and loaded.meta["has_optimizer"] is False
    ids = torch.randint(0, 64, (1, 8))
    assert torch.equal(er._logits(model, ids), er._logits(loaded.model, ids))


def test_encoder_release_not_listed(tmp_path):
    from candide_probe.checkpoints import discover
    _release(tmp_path, kind="encoder")
    assert discover([tmp_path]) == []
