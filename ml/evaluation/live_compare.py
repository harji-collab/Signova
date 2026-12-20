"""Live webcam comparison: landmark MLP (through SIGNOVA's real recognition engine) vs MobileNetV3 CNN.

You sign; the tool records what each model outputs. Nothing is saved except the per-trial results
(no images or video): data/isl_images/live_trials.jsonl.

    .venv\\Scripts\\python -m ml.evaluation.live_compare
    .venv\\Scripts\\python -m ml.evaluation.live_compare --mlp <static model id> --cnn <image model id> --camera 0

Keys:
  a-z / 1-9   choose the sign you are about to perform (target)
  0           target = "not signing" (rest, scratch, fidget...) - measures false outputs
  SPACE       start a 4-second trial for the current target
  q / ESC     quit and print the summary

Both models see the same frames. The MLP runs exactly as in the app: MediaPipe hands -> SIGNOVA
engine (hold detection, smoothing, calibrated thresholds, unknown-sign gate, hand-count rule).
The CNN gets a square crop around the detected hands (the dataset images are hand close-ups),
its probabilities are averaged over the same hold window, and the same accept rule
(p >= 0.85, margin >= 0.2) is applied.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from backend.app.services.recognition.engine import EngineConfig, RecognitionEngine
from ml.collection.extractor import PyLandmarkExtractor
from ml.datasets.isl_images.labels import WORK_DIR
from ml.models.classifier import OnnxGestureClassifier, softmax
from ml.models.registry import ModelRegistry
from ml.preprocessing.landmarks import LandmarkFrame

ROOT = Path(__file__).resolve().parents[2]
TRIAL_S = 4.0


def hand_crop(rgb: np.ndarray, frame: dict, scale: float = 1.6) -> np.ndarray | None:
    from PIL import Image

    pts = [p for k in ("left_hand", "right_hand") if frame.get(k) for p in frame[k]]
    if not pts:
        return None
    h, w = rgb.shape[:2]
    xs = np.array([p[0] for p in pts]) * w
    ys = np.array([p[1] for p in pts]) * h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * scale
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    img = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge") if pad else rgb
    crop = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    if crop.size == 0:
        return None
    return np.asarray(Image.fromarray(crop).resize((128, 128), Image.BILINEAR))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlp", default=None, help="static model id (default: deployed static model)")
    ap.add_argument("--cnn", default=None, help="image model id (default: latest image model)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--models-dir", default=str(ROOT / "ml" / "models"))
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort

    reg = ModelRegistry(Path(a.models_dir))
    mlp_id = a.mlp or (reg.deployed("static") or {}).get("id")
    if not mlp_id:
        raise SystemExit("no static model deployed; pass --mlp <model id>")
    images = reg.list("image")
    cnn_id = a.cnn or (images[-1]["id"] if images else None)
    mlp = OnnxGestureClassifier(reg.run_dir(mlp_id))
    cnn = cnn_meta = None
    if cnn_id:
        cnn = ort.InferenceSession(str(reg.run_dir(cnn_id) / "model.onnx"), providers=["CPUExecutionProvider"])
        cnn_meta = reg.metadata(cnn_id)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")
    ok, bgr = cap.read()
    if not ok:
        raise SystemExit("camera returned no frame")
    aspect = bgr.shape[1] / bgr.shape[0]
    ex = PyLandmarkExtractor(use_pose=True, use_face=False)
    cfg = EngineConfig()
    out_path = WORK_DIR / "live_trials.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target, trial_end, trial = None, 0.0, None
    cnn_window: deque = deque(maxlen=cfg.static_hold_frames)
    engine = RecognitionEngine(cfg, mlp, None, lambda g: True, camera_aspect=aspect)
    mlp_last, cnn_last, results = "", "", []
    t_mlp, t_cnn = [], []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            now = time.time() * 1000
            frame = ex.extract(rgb, now)
            t0 = time.perf_counter()
            decisions = engine.process(LandmarkFrame.from_dict(frame))
            t_mlp.append((time.perf_counter() - t0) * 1000)
            for d in decisions:
                mlp_last = f"{d.status}:{d.gloss or ''} {d.confidence or 0:.2f}"
                if trial and d.status == "accepted" and trial["mlp"] is None:
                    trial["mlp"] = d.gloss
            if cnn is not None:
                crop = hand_crop(rgb, frame)
                if crop is None:
                    cnn_window.clear()
                else:
                    t0 = time.perf_counter()
                    x = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
                    p = softmax(cnn.run(None, {"image": x})[0], cnn_meta["temperature"])[0]
                    t_cnn.append((time.perf_counter() - t0) * 1000)
                    cnn_window.append(p)
                    if engine.state == "holding" and len(cnn_window) == cnn_window.maxlen:
                        pm = np.mean(cnn_window, axis=0)
                        s = np.sort(pm)
                        lab = cnn_meta["labels"][int(pm.argmax())]
                        accepted = s[-1] >= 0.85 and s[-1] - s[-2] >= 0.2
                        cnn_last = f"{'accepted' if accepted else 'rejected'}:{lab} {s[-1]:.2f}"
                        if trial and accepted and trial["cnn"] is None:
                            trial["cnn"] = lab
            if trial and now >= trial_end:
                trial["finished_at"] = time.time()
                results.append(trial)
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(trial) + "\n")
                print(f"trial target={trial['target']}  mlp={trial['mlp']}  cnn={trial['cnn']}")
                trial = None
            view = cv2.flip(bgr, 1)  # mirror only the display
            lines = [f"target: {target or '-'} (keys a-z 1-9, 0 = not signing, SPACE = trial, q = quit)",
                     f"MLP: {mlp_last}   state={engine.state}", f"CNN: {cnn_last}",
                     f"TRIAL {max(0.0, (trial_end - now) / 1000):.1f}s" if trial else ""]
            for k, s in enumerate(lines):
                cv2.putText(view, s, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("SIGNOVA live comparison", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if ord("a") <= key <= ord("z"):
                target = f"FS_{chr(key).upper()}"
            elif ord("1") <= key <= ord("9"):
                target = f"NUM_{chr(key)}"
            elif key == ord("0"):
                target = "_NONE"
            elif key == 32 and target and not trial:
                engine.reset()
                cnn_window.clear()
                trial = {"target": target, "mlp": None, "cnn": None, "mlp_model": mlp_id, "cnn_model": cnn_id,
                         "camera_aspect": round(aspect, 4), "started_at": time.time()}
                trial_end = now + TRIAL_S * 1000
    finally:
        cap.release()
        ex.close()
        cv2.destroyAllWindows()
    if results:
        for name in ("mlp", "cnn"):
            sign = [r for r in results if r["target"] != "_NONE"]
            none = [r for r in results if r["target"] == "_NONE"]
            corr = sum(r[name] == r["target"] for r in sign)
            wrong = sum(r[name] not in (None, r["target"]) for r in sign)
            fa = sum(r[name] is not None for r in none)
            print(f"{name.upper()}: sign trials {len(sign)}: correct {corr}, wrong output {wrong}, no output "
                  f"{len(sign) - corr - wrong};  not-signing trials {len(none)}: false outputs {fa}")
        print(f"per-frame latency: MLP engine {np.mean(t_mlp):.2f} ms" +
              (f", CNN {np.mean(t_cnn):.2f} ms" if t_cnn else "") + " (MediaPipe extraction not included)")
        print(f"results appended to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
