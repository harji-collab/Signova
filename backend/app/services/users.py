"""Local user profiles, consents and gesture calibration."""
from __future__ import annotations

import numpy as np

from ml.preprocessing.landmarks import PRESENT_LEFT, PRESENT_POSE, PRESENT_RIGHT, LandmarkSequence

from ..core.errors import AppError
from ..db.database import Database
from ..db.models import UserProfile

DEFAULT_USER = "local"


class UserService:
    def __init__(self, db: Database):
        self.db = db

    def get_or_create(self, user_id: str = DEFAULT_USER) -> UserProfile:
        with self.db.session() as s:
            u = s.get(UserProfile, user_id)
            if u is None:
                u = UserProfile(id=user_id, display_name=user_id, favorite_glosses=[], hidden_glosses=[])
                s.add(u)
                s.flush()
            return u

    def update(self, user_id: str, changes: dict) -> UserProfile:
        self.get_or_create(user_id)
        with self.db.session() as s:
            u = s.get(UserProfile, user_id)
            for k, v in changes.items():
                if v is not None and hasattr(u, k):
                    setattr(u, k, v)
            s.flush()
            return u

    def calibrate(self, user_id: str, seq: LandmarkSequence) -> dict:
        """Estimate the user's neutral rest position from a few seconds of resting hands.

        The rest zone is the image height below which hands are treated as "resting"
        (not signing). It is set slightly above the lowest observed resting wrist position.
        """
        wrists = []
        for col, hand in ((PRESENT_LEFT, seq.left_hand), (PRESENT_RIGHT, seq.right_hand)):
            m = seq.present[:, col]
            if np.any(m):
                wrists.extend(hand[m, 0, 1].tolist())
        pose_ok = seq.present[:, PRESENT_POSE]
        if not wrists and not np.any(pose_ok):
            raise AppError("calibration needs visible hands or upper body; none detected", code="CALIBRATION_FAILED")
        calib: dict = {"frames": len(seq)}
        if np.any(pose_ok):
            sw = np.linalg.norm(seq.pose[pose_ok, 11, :2] - seq.pose[pose_ok, 12, :2], axis=1)
            calib["shoulder_width"] = round(float(np.median(sw)), 4)
            calib["shoulder_y"] = round(float(np.median((seq.pose[pose_ok, 11, 1] + seq.pose[pose_ok, 12, 1]) / 2)), 4)
        if wrists:
            rest = float(np.percentile(wrists, 10))
            # require the rest position to be clearly below the shoulders to be meaningful
            if "shoulder_y" in calib and rest <= calib["shoulder_y"] + 0.1:
                calib["rest_zone_y"] = None
                calib["warning"] = "hands were not lowered below the chest; rest zone disabled"
            else:
                calib["rest_zone_y"] = round(max(0.0, rest - 0.03), 4)
        else:
            calib["rest_zone_y"] = None
            calib["warning"] = "hands out of frame while resting; rest zone disabled (hands leaving frame already ends a sign)"
        self.update(user_id, {"calibration": calib})
        return calib


def profile_out(u: UserProfile) -> dict:
    return {
        "id": u.id,
        "display_name": u.display_name,
        "dominant_hand": u.dominant_hand,
        "preferred_language": u.preferred_language,
        "threshold_offset": u.threshold_offset,
        "favorite_glosses": u.favorite_glosses or [],
        "hidden_glosses": u.hidden_glosses or [],
        "calibration": u.calibration,
        "consent_store_corrections": u.consent_store_corrections,
        "consent_training_samples": u.consent_training_samples,
        "consent_adaptation_examples": u.consent_adaptation_examples,
        "consent_external_upload": u.consent_external_upload,
    }
