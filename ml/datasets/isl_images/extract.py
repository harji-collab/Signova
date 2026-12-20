"""Phase 2 - MediaPipe hand-landmark extraction for every image, with an on-disk cache.

Uses the same MediaPipe Hand Landmarker model file the browser uses
(frontend/public/mediapipe/models/hand_landmarker.task) in IMAGE mode, up to two hands.

Per image the cache stores, without any per-hand normalisation (so the spatial relationship
between the hands is preserved exactly as detected):
    pts        (2, 21, 3)  normalized image landmarks, in MediaPipe detection order
    n_hands    0 / 1 / 2
    label      MediaPipe handedness label per detection ("Left"/"Right", assumes a mirrored image)
    score      handedness score per detection
    side       anatomical side resolved with the SAME rule as the browser (frontend/src/lib/landmarks.ts)
    w, h       image size (needed for aspect-ratio correction of normalized coordinates)

The cache is keyed by file md5 + extraction settings, so re-running only processes new or
changed images.

    .venv\\Scripts\\python -m ml.datasets.isl_images.extract --root "C:\\Users\\harji\\Downloads\\isl dataset\\Indian"
    .venv\\Scripts\\python -m ml.datasets.isl_images.extract --root ... --probe 20     # compare settings on a sample
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ml.collection.extractor import DEFAULT_MODEL_DIR, resolve_side

from .labels import WORK_DIR

CACHE_NAME = "landmarks.npz"
_DET = None
_CFG: dict = {}


def settings_key(cfg: dict) -> str:
    model = Path(cfg["model_path"])
    h = hashlib.sha256(model.read_bytes()).hexdigest()[:12] if model.exists() else "missing"
    blob = json.dumps({k: v for k, v in cfg.items() if k != "model_path"} | {"model_sha": h}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _init(cfg: dict) -> None:
    global _DET, _CFG
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    _CFG = cfg
    _DET = (mp, vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=cfg["model_path"]),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=cfg["min_detection"], min_hand_presence_confidence=cfg["min_presence"])))


def _extract(path: str) -> dict:
    from PIL import Image

    mp, det = _DET
    out = {"pts": np.zeros((2, 21, 3), np.float32), "n": 0, "label": ["", ""], "score": [0.0, 0.0],
           "side": ["", ""], "w": 0, "h": 0, "error": ""}
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            out["w"], out["h"] = im.size
            up = _CFG["upscale_to"]
            if up and max(im.size) < up:  # only enlarge small images; geometry is unchanged
                s = up / max(im.size)
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
            rgb = np.ascontiguousarray(np.asarray(im))
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        for k, lm in enumerate(res.hand_landmarks[:2]):
            pts = [[p.x, p.y, p.z] for p in lm]
            out["pts"][k] = np.asarray(pts, np.float32)
            cat = res.handedness[k][0] if res.handedness and res.handedness[k] else None
            out["label"][k] = cat.category_name if cat else ""
            out["score"][k] = float(cat.score) if cat else 0.0
            out["side"][k] = resolve_side(pts, out["label"][k] or None, None)
            out["n"] += 1
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def run(paths: list[str], cfg: dict, workers: int) -> list[dict]:
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cfg,)) as ex:
        return list(ex.map(_extract, paths, chunksize=32))


def default_cfg(upscale_to: int = 0, min_detection: float = 0.5) -> dict:
    return {"model_path": str(DEFAULT_MODEL_DIR / "hand_landmarker.task"), "num_hands": 2, "mode": "IMAGE",
            "upscale_to": upscale_to, "min_detection": min_detection, "min_presence": 0.5}


def load_cache(work: Path = WORK_DIR) -> dict:
    z = np.load(work / CACHE_NAME, allow_pickle=False)
    return {k: z[k] for k in z.files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--upscale-to", type=int, default=256, help="enlarge images smaller than this (0 = off)")
    ap.add_argument("--min-detection", type=float, default=0.5)
    ap.add_argument("--probe", type=int, default=0, help="only compare settings on N images per class")
    ap.add_argument("--work", default=str(WORK_DIR))
    a = ap.parse_args()
    work = Path(a.work)
    index = np.load(work / "index.npz")
    rel, md5, label, glosses = index["rel"], index["md5"], index["label"], index["glosses"]
    root = Path(a.root)

    if a.probe:
        rng = np.random.default_rng(0)
        pick = np.concatenate([rng.choice(np.flatnonzero(label == k), a.probe, replace=False)
                               for k in range(len(glosses))])
        paths = [str(root / r) for r in rel[pick]]
        report = {}
        for up in (0, 256, 384):
            for md in (0.5, 0.3):
                t0 = time.time()
                res = run(paths, default_cfg(up, md), a.workers)
                n = np.array([r["n"] for r in res])
                report[f"upscale={up},min_det={md}"] = {
                    "any_hand": round(float((n > 0).mean()), 4), "two_hands": round(float((n == 2).mean()), 4),
                    "seconds": round(time.time() - t0, 1)}
                print(f"upscale={up:>3} min_det={md}: any hand {np.mean(n > 0):.3f}  two hands {np.mean(n == 2):.3f}  "
                      f"({time.time() - t0:.1f}s for {len(paths)})")
        (work / "extraction_probe.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return 0

    cfg = default_cfg(a.upscale_to, a.min_detection)
    key = settings_key(cfg)
    cache_path = work / CACHE_NAME
    cached: dict[str, int] = {}
    old = None
    if cache_path.exists():
        old = load_cache(work)
        if str(old["settings_key"]) == key:
            cached = {m: i for i, m in enumerate(old["md5"])}
    todo = [i for i, m in enumerate(md5) if m not in cached]
    print(f"{len(rel)} images, {len(rel) - len(todo)} cached, extracting {len(todo)} "
          f"(upscale_to={cfg['upscale_to']}, min_detection={cfg['min_detection']})")
    t0 = time.time()
    fresh = run([str(root / rel[i]) for i in todo], cfg, a.workers) if todo else []
    print(f"extraction took {time.time() - t0:.1f}s")
    fresh_by = dict(zip(todo, fresh))

    N = len(rel)
    pts = np.zeros((N, 2, 21, 3), np.float32)
    n_hands = np.zeros(N, np.int8)
    lab = np.full((N, 2), "", dtype="<U5")
    side = np.full((N, 2), "", dtype="<U5")
    score = np.zeros((N, 2), np.float32)
    wh = np.zeros((N, 2), np.int32)
    errors = []
    for i in range(N):
        if i in fresh_by:
            r = fresh_by[i]
            pts[i], n_hands[i], lab[i], side[i], score[i], wh[i] = (r["pts"], r["n"], r["label"], r["side"],
                                                                    r["score"], (r["w"], r["h"]))
            if r["error"]:
                errors.append((str(rel[i]), r["error"]))
        else:
            j = cached[md5[i]]
            pts[i], n_hands[i], lab[i], side[i], score[i], wh[i] = (old["pts"][j], old["n_hands"][j], old["label"][j],
                                                                    old["side"][j], old["score"][j], old["wh"][j])
    np.savez_compressed(cache_path, rel=rel, md5=md5, pts=pts, n_hands=n_hands, label=lab, side=side, score=score,
                        wh=wh, settings_key=np.array(key), settings=np.array(json.dumps(cfg)))
    det = n_hands > 0
    print(f"hands detected in {det.mean():.4f} of images; two hands in {(n_hands == 2).mean():.4f}; errors {len(errors)}")
    for e in errors[:10]:
        print("  error", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
