"""Offline landmark recorder (OpenCV webcam + MediaPipe). Stores LANDMARKS ONLY - no images/video.

    .venv\\Scripts\\python -m ml.collection.collect --label HELLO --kind static --signer s01
    .venv\\Scripts\\python -m ml.collection.collect --label THANK_YOU --kind dynamic --signer s02 --count 20

Keys in the preview window:
    SPACE  record one sample (3-2-1 countdown, then capture)
    d      delete the last sample recorded in this session
    q/ESC  quit (camera is released)

The label must be a validated vocabulary sign (or the reserved _NONE class).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.collection.extractor import DEFAULT_MODEL_DIR, PyLandmarkExtractor  # noqa: E402
from ml.datasets.store import DatasetError, DatasetStore  # noqa: E402
from ml.preprocessing.landmarks import LandmarkSequence  # noqa: E402
from ml.vocabulary import NONE_LABEL, Vocabulary  # noqa: E402

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw(cv2, img, frame: dict) -> None:
    h, w = img.shape[:2]
    for key, color in (("left_hand", (255, 128, 0)), ("right_hand", (0, 200, 255))):
        pts = frame.get(key)
        if not pts:
            continue
        xy = [(int(p[0] * w), int(p[1] * h)) for p in pts]
        for a, b in HAND_EDGES:
            cv2.line(img, xy[a], xy[b], color, 2)
        cv2.putText(img, "L" if key == "left_hand" else "R", xy[0], cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--kind", choices=["static", "dynamic"], required=True)
    ap.add_argument("--signer", required=True, help="pseudonymous signer id, e.g. s01 (no real names needed)")
    ap.add_argument("--dominant-hand", choices=["right", "left"], default="right")
    ap.add_argument("--count", type=int, default=10, help="stop after this many samples")
    ap.add_argument("--seconds", type=float, default=None, help="capture length (default 1.0 static / 2.5 dynamic)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--dataset-dir", default=str(ROOT / "ml" / "datasets" / "local"))
    ap.add_argument("--vocabulary", default=str(ROOT / "ml" / "datasets" / "vocabulary.json"))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    a = ap.parse_args()

    vocab = Vocabulary(Path(a.vocabulary))
    if a.label != NONE_LABEL and not vocab.is_usable(a.label):
        print(f"ERROR: '{a.label}' is not a validated vocabulary sign. Validate it first "
              f"(POST /api/vocabulary/{a.label}/validation).")
        return 2
    import cv2

    store = DatasetStore(Path(a.dataset_dir))
    extractor = PyLandmarkExtractor(Path(a.model_dir), use_face=not a.no_face)
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"ERROR: could not open camera {a.camera} (in use by another app, or permission denied in "
              "Windows Settings > Privacy > Camera).")
        extractor.close()
        return 1
    seconds = a.seconds or (1.0 if a.kind == "static" else 2.5)
    saved: list[str] = []
    state, t_state, frames = "idle", 0.0, []
    t0 = time.perf_counter()
    try:
        while len(saved) < a.count:
            ok, bgr = cap.read()
            if not ok:
                print("ERROR: camera stopped delivering frames")
                return 1
            now = time.perf_counter()
            frame = extractor.extract(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (now - t0) * 1000)
            view = cv2.flip(bgr, 1)  # mirror for display only
            mirrored = {k: ([[1 - p[0], p[1], p[2]] for p in v] if k.endswith("_hand") and v else v)
                        for k, v in frame.items()}
            draw(cv2, view, mirrored)
            if state == "countdown":
                left = 3 - (now - t_state)
                if left <= 0:
                    state, t_state, frames = "recording", now, []
                else:
                    cv2.putText(view, str(int(left) + 1), (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 4)
            if state == "recording":
                frames.append(frame)
                cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
                if now - t_state >= seconds:
                    state = "idle"
                    try:
                        meta = store.add_sample(LandmarkSequence.from_dicts(frames), a.label, a.kind, a.signer,
                                                source="cli", dominant_hand=a.dominant_hand)
                        saved.append(meta.id)
                        print(f"saved {meta.id} ({meta.n_frames} frames, {meta.hand_frames} with hands) "
                              f"[{len(saved)}/{a.count}]")
                    except DatasetError as exc:
                        print(f"NOT saved: {exc}")
            cv2.putText(view, f"{a.label} ({a.kind}) {len(saved)}/{a.count}  SPACE=record d=delete q=quit",
                        (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow("SIGNOVA collector (landmarks only)", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and state == "idle":
                state, t_state = "countdown", now
            if key == ord("d") and saved and state == "idle":
                sid = saved.pop()
                store.delete_sample(sid)
                print(f"deleted {sid}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
    print(f"done: {len(saved)} sample(s) saved for {a.label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
