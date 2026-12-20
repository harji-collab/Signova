"""ONNX export with numerical parity verification.

Also usable standalone to re-export a checkpoint:
    python -m ml.training.export_onnx --run-dir ml/models/runs/<model_id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.preprocessing.features import FeatureConfig

from .models import build_model

OPSET = 17


def export(model: torch.nn.Module, kind: str, cfg: FeatureConfig, out_path: Path,
           metadata: dict[str, str] | None = None) -> dict:
    """Export + verify. `metadata` (e.g. the class-label mapping) is embedded as ONNX metadata_props."""
    model = model.cpu().eval()
    if kind == "static":
        dummy = torch.randn(2, cfg.static_dim)
        axes = {"features": {0: "batch"}, "logits": {0: "batch"}}
    else:
        dummy = torch.randn(2, cfg.sequence_length, cfg.dynamic_dim)
        axes = {"features": {0: "batch"}, "logits": {0: "batch"}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (dummy,), str(out_path), input_names=["features"], output_names=["logits"],
                      dynamic_axes=axes, opset_version=OPSET, do_constant_folding=True, dynamo=False)
    import onnx
    import onnxruntime as ort

    proto = onnx.load(str(out_path))
    if metadata:
        onnx.helper.set_model_props(proto, {str(k): str(v) for k, v in metadata.items()})
        onnx.save(proto, str(out_path))
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    probe = dummy if kind == "static" else torch.randn(3, cfg.sequence_length, cfg.dynamic_dim)
    with torch.no_grad():
        ref = model(probe).numpy()
    got = sess.run(None, {"features": probe.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max |torch - onnx| = {max_diff}")
    return {"opset": OPSET, "parity_max_abs_diff": max_diff, "size_bytes": out_path.stat().st_size}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    cfg = FeatureConfig.from_dict(meta["feature_config"])
    in_dim = cfg.static_dim if meta["kind"] == "static" else cfg.dynamic_dim
    model = build_model(meta["kind"], in_dim, len(meta["labels"]), meta.get("arch"))
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    info = export(model, meta["kind"], cfg, run / "model.onnx")
    print(f"exported {run / 'model.onnx'}: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
