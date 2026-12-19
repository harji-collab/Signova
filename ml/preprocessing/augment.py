"""Configurable landmark-space data augmentation (applied to TRAINING splits only)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .landmarks import PRESENT_FACE, PRESENT_LEFT, PRESENT_POSE, PRESENT_RIGHT, LandmarkSequence


@dataclass(frozen=True)
class AugmentConfig:
    copies: int = 4                   # augmented copies generated per training sample
    rotate_deg: float = 10.0          # in-plane rotation range (+/-)
    scale: float = 0.10               # isotropic scale jitter (+/-)
    translate: float = 0.05           # translation jitter in normalized image units (+/-)
    jitter_std: float = 0.004         # gaussian noise per landmark
    time_warp: float = 0.20           # playback speed jitter for dynamic samples (+/-)
    frame_drop: float = 0.10          # probability of dropping each frame (dynamic only)
    hand_dropout: float = 0.03        # probability of blanking a hand in a frame (simulates tracking loss)

    def to_dict(self) -> dict:
        return asdict(self)


def _affine(seq: LandmarkSequence, rng: np.random.Generator, cfg: AugmentConfig) -> LandmarkSequence:
    theta = np.deg2rad(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    s = 1.0 + rng.uniform(-cfg.scale, cfg.scale)
    tx, ty = rng.uniform(-cfg.translate, cfg.translate, size=2)
    c, si = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -si], [si, c]], np.float32) * s
    centre = np.array([0.5, 0.5], np.float32)
    out = seq.slice(0, len(seq))
    for arr, col in ((out.left_hand, PRESENT_LEFT), (out.right_hand, PRESENT_RIGHT),
                     (out.pose, PRESENT_POSE), (out.face, PRESENT_FACE)):
        mask = out.present[:, col]
        if not np.any(mask):
            continue
        xy = arr[mask, :, :2] - centre
        xy = xy @ rot.T + centre + np.array([tx, ty], np.float32)
        xy += rng.normal(0.0, cfg.jitter_std, size=xy.shape).astype(np.float32)
        arr[mask, :, :2] = xy
    return out


def _time_ops(seq: LandmarkSequence, rng: np.random.Generator, cfg: AugmentConfig) -> LandmarkSequence:
    T = len(seq)
    if T < 4:
        return seq
    speed = 1.0 + rng.uniform(-cfg.time_warp, cfg.time_warp)
    new_T = max(4, int(round(T / speed)))
    idx = np.clip(np.round(np.linspace(0, T - 1, new_T)).astype(int), 0, T - 1)
    keep = rng.random(new_T) >= cfg.frame_drop
    keep[0] = keep[-1] = True
    idx = idx[keep]
    out = LandmarkSequence(
        left_hand=seq.left_hand[idx].copy(),
        right_hand=seq.right_hand[idx].copy(),
        pose=seq.pose[idx].copy(),
        face=seq.face[idx].copy(),
        present=seq.present[idx].copy(),
        timestamps=np.linspace(seq.timestamps[0], seq.timestamps[0] + (seq.timestamps[-1] - seq.timestamps[0]) / speed,
                               len(idx)),
    )
    return out


def _hand_dropout(seq: LandmarkSequence, rng: np.random.Generator, p: float) -> LandmarkSequence:
    if p <= 0:
        return seq
    for arr, col in ((seq.left_hand, PRESENT_LEFT), (seq.right_hand, PRESENT_RIGHT)):
        drop = (rng.random(len(seq)) < p) & seq.present[:, col]
        # never remove every hand frame
        if drop.sum() >= seq.present[:, col].sum():
            continue
        seq.present[drop, col] = False
        arr[drop] = 0.0
    return seq


def augment(seq: LandmarkSequence, rng: np.random.Generator, cfg: AugmentConfig, dynamic: bool) -> LandmarkSequence:
    out = _affine(seq, rng, cfg)
    if dynamic:
        out = _time_ops(out, rng, cfg)
    return _hand_dropout(out, rng, cfg.hand_dropout)
