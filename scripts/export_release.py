#!/usr/bin/env python3
"""
Export the released models to a pickle-free directory for Hugging Face, and check it.

Training checkpoints hold optimizer state and pickled config classes, which a reader
should not have to unpickle. The export keeps the weights (safetensors), the model
configuration (config.json), the tokenizer, and a provenance record (release.json:
source checkpoint, its sha256, step, code commit). Before writing anything it reloads
the export and requires the same logits as the training checkpoint on a fixed input
(float32, CPU): max absolute difference must be 0, or the export stops.

  PYTHONPATH=. python scripts/export_release.py decoder \
      --checkpoint runs/full/candide-v2g-224m-b48k/checkpoints/final.pt \
      --tokenizer /data/pretrain_candide/tokenizer_v2g/tokenizer.json --out release/decoder
  PYTHONPATH=. python scripts/export_release.py encoder \
      --checkpoint runs/enc/candide-encoder-v2g-qk/checkpoints/final.pt \
      --tokenizer /data/pretrain_candide/tokenizer_v2g/tokenizer.json --out release/encoder

Load an export with `load_decoder(dir)` / `load_encoder(dir)` from this module.
"""
import argparse
import dataclasses
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                               check=True).stdout.strip()
    except Exception:
        return None


# ------------------------------------------------------------------ decoder
def _decoder_module():
    return importlib.import_module("ramanujan.training.train_candide18c")


def decoder_from_config(cfg: dict):
    T = _decoder_module()
    fields = {f.name for f in dataclasses.fields(T.ModelConfig)}
    return T.setup_model(T.ModelConfig(**{k: v for k, v in cfg.items() if k in fields}))


def load_decoder(directory, device="cpu"):
    from safetensors.torch import load_model
    d = Path(directory)
    model = decoder_from_config(json.loads((d / "config.json").read_text()))
    load_model(model, str(d / "model.safetensors"))
    return model.to(device).eval()


def _decoder_source(checkpoint):
    import torch
    from memorization_probe import load_run
    model = load_run(checkpoint, torch.device("cpu"))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"] if isinstance(cfg, dict) else cfg.model
    mcfg = mcfg if isinstance(mcfg, dict) else dataclasses.asdict(mcfg)
    step = int(ckpt.get("step", -1))
    del ckpt
    return model, mcfg, step


# ------------------------------------------------------------------ encoder
def _encoder_classes():
    m = importlib.import_module("ramanujan.models.architectures.encoder")
    return m.CandideEncoder, m.CandideEncoderConfig


def load_encoder(directory, device="cpu"):
    from safetensors.torch import load_model
    Enc, Cfg = _encoder_classes()
    d = Path(directory)
    model = Enc(Cfg.from_dict(json.loads((d / "config.json").read_text())))
    load_model(model, str(d / "model.safetensors"))
    return model.to(device).eval()


def _encoder_source(checkpoint):
    import torch
    Enc, Cfg = _encoder_classes()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mcfg = ckpt["model_config"]
    model = Enc(Cfg.from_dict(mcfg))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    step = int(ckpt.get("step", -1))
    del ckpt
    return model.eval(), mcfg, step


# ------------------------------------------------------------------ export + check
def _logits(model, ids):
    import torch
    with torch.no_grad():
        out = model(ids)
    out = out[0] if isinstance(out, (tuple, list)) else out
    out = out.logits if hasattr(out, "logits") else out
    return out.float()


def export(kind, checkpoint, tokenizer, out, n_tokens=256, seed=0):
    import torch
    from safetensors.torch import save_model
    model, mcfg, step = (_decoder_source if kind == "decoder" else _encoder_source)(checkpoint)
    model = model.float().cpu().eval()
    vocab = int(mcfg["vocab_size"])
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab, (2, n_tokens), generator=g)
    ref = _logits(model, ids)

    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    save_model(model, str(tmp / "model.safetensors"))   # handles tied embeddings
    (tmp / "config.json").write_text(json.dumps(mcfg, indent=1, default=str))
    shutil.copy(tokenizer, tmp / "tokenizer.json")

    reloaded = (load_decoder if kind == "decoder" else load_encoder)(tmp)
    diff = (ref - _logits(reloaded, ids)).abs().max().item()
    if diff != 0.0:
        raise SystemExit(f"export check failed: max |logit difference| = {diff}; nothing written to {out}")

    (tmp / "release.json").write_text(json.dumps({
        "kind": kind, "source_checkpoint": str(checkpoint), "source_sha256": sha256(checkpoint),
        "step": step, "code_commit": git_commit(), "tokenizer_sha256": sha256(tokenizer),
        "check": {"input": f"2x{n_tokens} random ids, seed {seed}", "max_abs_logit_diff": diff},
    }, indent=1))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    n_params = sum(p.numel() for p in reloaded.parameters())
    print(f"{kind}: {n_params / 1e6:.1f}M parameters, step {step}, logits identical -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["decoder", "encoder"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    export(a.kind, a.checkpoint, a.tokenizer, a.out)


if __name__ == "__main__":
    main()
