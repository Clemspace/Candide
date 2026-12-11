"""Round trip of scripts/export_release.py on a tiny decoder (needs torch and safetensors)."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("export_release", SCRIPTS / "export_release.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def test_decoder_roundtrip(tmp_path):
    from safetensors.torch import save_model
    T = er._decoder_module()
    cfg = dataclasses.asdict(T.ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                                           n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
                                           qk_norm=True))
    model = er.decoder_from_config(cfg).eval()
    save_model(model, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    ids = torch.randint(0, 64, (2, 8))
    assert torch.equal(er._logits(model, ids), er._logits(er.load_decoder(tmp_path), ids))
