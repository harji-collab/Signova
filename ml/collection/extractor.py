"""Python MediaPipe Tasks landmark extractor producing the same frame format as the browser
(frontend/src/lib/landmarks.ts), including the same handedness resolution rule."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ml.preprocessing.landmarks import FACE_SUBSET

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT / "frontend" / "public" / "mediapipe" / "models"


def resolve_side(hand: list, label: str | None, pose: list | None) -> str:
    """Assign a detected hand to the signer's anatomical side.

    Prefer proximity to pose wrists (15 = signer's left, 16 = signer's right). Otherwise use
    MediaPipe's handedness label swapped, because the classifier assumes a mirrored image while
    we process the raw (unmirrored) camera image.
    """
    if pose is not None and pose[15][3] > 0.3 and pose[16][3] > 0.3:
        wx, wy = hand[0][0], hand[0][1]
        dl = (pose[15][0] - wx) ** 2 + (pose[15][1] - wy) ** 2
        dr = (pose[16][0] - wx) ** 2 + (pose[16][1] - wy) ** 2
        return "left" if dl < dr else "right"
    return "right" if label == "Left" else "left"


class PyLandmarkExtractor:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, use_pose: bool = True, use_face: bool = True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        missing = [n for n in ("hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task")
                   if not (Path(model_dir) / n).exists()]
        if missing:
            raise FileNotFoundError(f"MediaPipe models missing in {model_dir}: {missing}. "
                                    "Run: .venv\\Scripts\\python scripts\\download_assets.py")
        mode = vision.RunningMode.VIDEO
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(model_dir) / "hand_landmarker.task")),
            running_mode=mode, num_hands=2, min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(model_dir) / "pose_landmarker_lite.task")),
            running_mode=mode, num_poses=1)) if use_pose else None
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(model_dir) / "face_landmarker.task")),
            running_mode=mode, num_faces=1)) if use_face else None
        self._last_ts = -1

    def extract(self, rgb: np.ndarray, ts_ms: float) -> dict[str, Any]:
        """rgb: HxWx3 uint8 UNMIRRORED camera frame."""
        ts = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        hres = self.hand.detect_for_video(image, ts)
        pose = None
        if self.pose is not None:
            pres = self.pose.detect_for_video(image, ts)
            if pres.pose_landmarks:
                pose = [[round(p.x, 4), round(p.y, 4), round(p.z, 4), round(p.visibility or 1.0, 4)]
                        for p in pres.pose_landmarks[0]]
        face = None
        if self.face is not None:
            fres = self.face.detect_for_video(image, ts)
            if fres.face_landmarks:
                lm = fres.face_landmarks[0]
                face = [[round(lm[i].x, 4), round(lm[i].y, 4), round(lm[i].z, 4)] for i in FACE_SUBSET]
        frame: dict[str, Any] = {"t": float(ts), "left_hand": None, "right_hand": None, "pose": pose, "face": face}
        for i, lm in enumerate(hres.hand_landmarks):
            pts = [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in lm]
            label = hres.handedness[i][0].category_name if hres.handedness and hres.handedness[i] else None
            side = resolve_side(pts, label, pose)
            key = f"{side}_hand"
            other = "left_hand" if side == "right" else "right_hand"
            if frame[key] is None:
                frame[key] = pts
            elif frame[other] is None:
                frame[other] = pts
        return frame

    def close(self) -> None:
        for t in (self.hand, self.pose, self.face):
            if t is not None:
                t.close()
