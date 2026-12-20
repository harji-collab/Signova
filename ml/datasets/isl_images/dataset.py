"""Assemble cached hand landmarks into SIGNOVA landmark arrays + leakage-safe splits.

Detections are placed into the signer's anatomical left/right hand slots with exactly the rule
the browser uses (MediaPipe label swapped, because the image is treated as unmirrored), and the
image aspect ratio is kept so features can correct for non-square frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml.preprocessing.features import FeatureConfig, frame_features
from ml.preprocessing.landmarks import PRESENT_LEFT, PRESENT_RIGHT, LandmarkSequence

from .labels import WORK_DIR

HANDS_CONFIG = FeatureConfig(use_pose=False, use_face=False, reference="hands", static_window=8)


@dataclass
class LandmarkData:
    rel: np.ndarray          # (N,) relative image paths
    y: np.ndarray            # (N,) class index
    glosses: list[str]
    split: np.ndarray        # train / val / test / guard / external
    n_hands: np.ndarray      # (N,) detections
    left: np.ndarray         # (N, 21, 3) signer's left hand (zeros if absent)
    right: np.ndarray        # (N, 21, 3)
    present: np.ndarray      # (N, 2) [left, right]
    aspect: np.ndarray       # (N,) width / height
    hand_score: np.ndarray   # (N, 2) handedness confidence per detection

    def sequence(self, idx: np.ndarray | None = None) -> LandmarkSequence:
        """All selected images as one T=N 'sequence' (per-frame features are independent)."""
        idx = np.arange(len(self.y)) if idx is None else idx
        seq = LandmarkSequence.empty(len(idx))
        seq.left_hand[:] = self.left[idx]
        seq.right_hand[:] = self.right[idx]
        seq.present[:, PRESENT_LEFT] = self.present[idx, 0]
        seq.present[:, PRESENT_RIGHT] = self.present[idx, 1]
        seq.meta["aspect"] = self.aspect[idx].astype(np.float32)
        return seq


def load(work: Path = WORK_DIR) -> LandmarkData:
    z = np.load(work / "index.npz")
    sp = np.load(work / "split.npz")
    lm = np.load(work / "landmarks.npz")
    if not np.array_equal(z["rel"], lm["rel"]):
        raise RuntimeError("landmark cache does not match the dataset index; re-run extract.py")
    N = len(z["rel"])
    left = np.zeros((N, 21, 3), np.float32)
    right = np.zeros((N, 21, 3), np.float32)
    present = np.zeros((N, 2), bool)
    pts, side, n = lm["pts"], lm["side"], lm["n_hands"]
    for i in range(N):
        for k in range(int(n[i])):
            s = side[i, k]
            if s == "left" and not present[i, 0]:
                left[i], present[i, 0] = pts[i, k], True
            elif s == "right" and not present[i, 1]:
                right[i], present[i, 1] = pts[i, k], True
            elif not present[i, 0]:
                left[i], present[i, 0] = pts[i, k], True
            elif not present[i, 1]:
                right[i], present[i, 1] = pts[i, k], True
    wh = lm["wh"].astype(np.float32)
    return LandmarkData(rel=z["rel"], y=z["label"].astype(np.int64), glosses=[str(g) for g in z["glosses"]],
                        split=sp["split"], n_hands=n.astype(np.int64), left=left, right=right, present=present,
                        aspect=wh[:, 0] / np.maximum(wh[:, 1], 1), hand_score=lm["score"])


def hand_profile(d: LandmarkData, mask: np.ndarray) -> dict[str, dict]:
    """Per class: fraction of detected images with two hands -> 'one' / 'two' handed."""
    out = {}
    for c, g in enumerate(d.glosses):
        m = mask & (d.y == c) & (d.n_hands > 0)
        two = float((d.n_hands[m] == 2).mean()) if m.any() else 0.0
        out[g] = {"two_hand_rate": round(two, 4), "hands": "two" if two >= 0.5 else "one"}
    return out


def complete_mask(d: LandmarkData, profile: dict[str, dict]) -> np.ndarray:
    """Images whose detection is complete for their class (>=1 hand; 2 for two-handed signs)."""
    need = np.array([2 if profile[g]["hands"] == "two" else 1 for g in d.glosses])
    return d.n_hands >= need[d.y]


def aspect_corrected(d: LandmarkData, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = d.aspect[idx][:, None, None]
    corr = np.array([1.0, 0.0, 1.0], np.float32)[None, None, :] * (a - 1.0) + 1.0
    return d.left[idx] * corr, d.right[idx] * corr


def augment(left: np.ndarray, right: np.ndarray, present: np.ndarray, rng: np.random.Generator,
            rotate_deg: float = 15.0, x_scale: float = 0.10, noise: float = 0.012, mirror_p: float = 0.5):
    """Vectorized landmark augmentation on aspect-corrected coordinates (aspect then = 1).

    In-plane rotation about the wrist centroid, horizontal stretch (simulates an unknown / wrong
    camera aspect ratio), landmark noise proportional to hand size, and mirroring (left-handed
    signing of the same letter: hands swap sides and are reflected). No hand is ever dropped:
    removing one hand of a two-handed sign would change its meaning.
    """
    N = len(left)
    L, R = left.copy(), right.copy()
    pl, pr = present[:, 0].copy(), present[:, 1].copy()
    cnt = np.maximum(pl.astype(np.float32) + pr, 1)
    centre = (L[:, 0, :2] * pl[:, None] + R[:, 0, :2] * pr[:, None]) / cnt[:, None]
    size_l = np.linalg.norm(L[:, 9, :2] - L[:, 0, :2], axis=1)
    size_r = np.linalg.norm(R[:, 9, :2] - R[:, 0, :2], axis=1)
    size = (size_l * pl + size_r * pr) / cnt
    th = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg, N)).astype(np.float32)
    c, s = np.cos(th), np.sin(th)
    sx = (1.0 + rng.uniform(-x_scale, x_scale, N)).astype(np.float32)
    mirror = rng.random(N) < mirror_p
    for H in (L, R):
        xy = H[..., :2] - centre[:, None, :]
        x = (c[:, None] * xy[..., 0] - s[:, None] * xy[..., 1]) * sx[:, None]
        y = s[:, None] * xy[..., 0] + c[:, None] * xy[..., 1]
        x = np.where(mirror[:, None], -x, x)
        H[..., 0] = x + centre[:, None, 0]
        H[..., 1] = y + centre[:, None, 1]
        H[..., :3] += rng.normal(0, 1, H.shape).astype(np.float32) * (noise * size)[:, None, None]
    # mirroring swaps the anatomical hands
    L2 = np.where(mirror[:, None, None], R, L)
    R2 = np.where(mirror[:, None, None], L, R)
    pres = np.stack([np.where(mirror, pr, pl), np.where(mirror, pl, pr)], axis=1)
    L2[~pres[:, 0]] = 0
    R2[~pres[:, 1]] = 0
    return L2, R2, pres


def features_from_arrays(left: np.ndarray, right: np.ndarray, present: np.ndarray, aspect: np.ndarray | float = 1.0,
                         cfg: FeatureConfig = HANDS_CONFIG) -> np.ndarray:
    seq = LandmarkSequence.empty(len(left))
    seq.left_hand[:], seq.right_hand[:] = left, right
    seq.present[:, PRESENT_LEFT], seq.present[:, PRESENT_RIGHT] = present[:, 0], present[:, 1]
    seq.meta["aspect"] = aspect
    return frame_features(seq, cfg)
