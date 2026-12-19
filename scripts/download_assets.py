"""Download MediaPipe landmark models once, for fully offline use.

Saves to frontend/public/mediapipe/models/ (served to the browser by Vite) and is also used by
the Python collection tool (ml/collection/collect.py). Files are git-ignored.

    .venv\\Scripts\\python scripts\\download_assets.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "frontend" / "public" / "mediapipe" / "models"
MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, url in MODELS.items():
        out = DEST / name
        if out.exists() and out.stat().st_size > 100_000:
            print(f"[skip] {name} already present ({out.stat().st_size // 1024} KB)")
            continue
        print(f"[get ] {name} <- {url}")
        try:
            tmp = out.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(out)
            print(f"       saved {out.stat().st_size // 1024} KB")
        except Exception as exc:  # network errors are reported, not fatal for the app
            ok = False
            print(f"[fail] {name}: {exc}. The browser will fall back to the CDN URL.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
