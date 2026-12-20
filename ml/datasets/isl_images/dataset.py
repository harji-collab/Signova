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
            rotate_deg: float = 15.0, x_scale: float = 0.10, noise: float = 0.012, mirror_p: float = 0.5,
            return_mirror: bool = False):
    """Vectorized landmark augmentation on aspect-corrected coordinates (aspect then = 1).

    In-plane rotation about the wrist centroid, horizontal stretch (simulates an unknown / wrong
    camera aspect ratio), landmark noise proportional to hand size, and mirroring (left-handed
    signing of the same letter: hands swap sides and are reflected). No hand is ever dropped:
    removing one hand of a two-handed sign would change its meaning.
    This is the "basic" profile used by the first models; see augment_realistic for the default.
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
    return (L2, R2, pres, mirror) if return_mirror else (L2, R2, pres)


# ---- realistic landmark augmentation ---------------------------------------------------------------
# Every transform below is a physically plausible variation of a REAL hand pose: a different camera
# viewpoint, a different signer's hand proportions, slightly different finger articulation, a
# different relative placement of the two hands. Magnitudes were fixed in advance from typical
# between-signer variation and were not tuned on any test or external images. In-plane roll stays at
# +-15 degrees (as in the basic profile) because this dataset distinguishes some signs mainly by
# tilt (FS_I is a diagonal index finger, NUM_1 an upright one).
REALISTIC = {"roll_deg": 15.0, "yaw_deg": 20.0, "pitch_deg": 20.0, "x_scale": 0.10, "noise": 0.012,
             "mirror_p": 0.5, "finger_len": 0.08, "palm_width": 0.08, "bend_deg": 8.0,
             "rel_hand_deg": 10.0, "rel_hand_shift": 0.08, "rel_hand_scale": 0.07}
# finger chains: (base joint, joints that move with it); MediaPipe 21-point hand order
_CHAINS = ((1, (2, 3, 4)), (5, (6, 7, 8)), (9, (10, 11, 12)), (13, (14, 15, 16)), (17, (18, 19, 20)))


def _rodrigues(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(N, 3) unit axes and (N,) angles in radians -> (N, 3, 3) rotation matrices."""
    K = np.zeros((len(axis), 3, 3), np.float32)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return (np.eye(3, dtype=np.float32)[None] + s * K + (1 - c) * (K @ K)).astype(np.float32)


def _euler(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Camera-viewpoint rotation (radians): yaw about the image y axis, pitch about x, roll about z."""
    N = len(yaw)
    ex, ey, ez = (np.tile(np.eye(3, dtype=np.float32)[i], (N, 1)) for i in range(3))
    return _rodrigues(ey, yaw) @ _rodrigues(ex, pitch) @ _rodrigues(ez, roll)


def _centre_and_size(L, R, pl, pr):
    cnt = np.maximum(pl.astype(np.float32) + pr, 1)
    centre = (L[:, 0, :] * pl[:, None] + R[:, 0, :] * pr[:, None]) / cnt[:, None]
    centre[:, 2] = 0.0  # MediaPipe hand z is relative to each wrist
    size = (np.linalg.norm(L[:, 9, :2] - L[:, 0, :2], axis=1) * pl
            + np.linalg.norm(R[:, 9, :2] - R[:, 0, :2], axis=1) * pr) / cnt
    return centre, np.maximum(size, 1e-6)


def _hand_variation(H: np.ndarray, rng: np.random.Generator, finger_len: float, palm_width: float,
                    bend_deg: float) -> None:
    """In place: another signer's hand proportions and slightly different finger articulation."""
    N = len(H)
    u = H[:, 9, :] - H[:, 0, :]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    for base, tail in _CHAINS:
        chain = [base, *tail]
        if base != 9 and palm_width > 0:  # palm width: move the whole finger sideways from the middle finger
            off = H[:, base, :] - H[:, 9, :]
            perp = off - (off * u).sum(1, keepdims=True) * u
            H[:, chain, :] += (rng.uniform(-palm_width, palm_width, N)[:, None] * perp)[:, None, :]
        b = H[:, base:base + 1, :]
        seg = H[:, list(tail), :] - b
        if bend_deg > 0:  # articulation: small rigid rotation of the finger about its base joint
            ax = rng.normal(size=(N, 3)).astype(np.float32)
            ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-6)
            seg = np.einsum("nij,nkj->nki", _rodrigues(ax, np.radians(rng.uniform(-bend_deg, bend_deg, N))), seg)
        if finger_len > 0:  # finger length relative to the palm
            seg = seg * (1.0 + rng.uniform(-finger_len, finger_len, N)).astype(np.float32)[:, None, None]
        H[:, list(tail), :] = b + seg


def _global(L, R, pl, pr, rot: np.ndarray, sx: np.ndarray, mirror: np.ndarray):
    """Rotate both hands about their wrist centroid, stretch x, mirror; swaps slots when mirrored."""
    centre, _ = _centre_and_size(L, R, pl, pr)
    out = []
    for H in (L, R):
        v = np.einsum("nij,nkj->nki", rot, H - centre[:, None, :])
        v[..., 0] *= sx[:, None]
        v[..., 0] = np.where(mirror[:, None], -v[..., 0], v[..., 0])
        out.append(v + centre[:, None, :])
    L2 = np.where(mirror[:, None, None], out[1], out[0]).astype(np.float32)
    R2 = np.where(mirror[:, None, None], out[0], out[1]).astype(np.float32)
    pres = np.stack([np.where(mirror, pr, pl), np.where(mirror, pl, pr)], axis=1)
    L2[~pres[:, 0]] = 0
    R2[~pres[:, 1]] = 0
    return L2, R2, pres


def augment_realistic(left: np.ndarray, right: np.ndarray, present: np.ndarray, rng: np.random.Generator,
                      return_mirror: bool = False, **overrides):
    """Realistic landmark augmentation on aspect-corrected coordinates (the default for training).

    Per hand: finger length +-8 %, palm width +-8 %, finger articulation +-8 degrees (rigid rotation
    of each finger about its base joint, so bone lengths are kept). Two-handed signs: one hand moves
    relative to the other (+-10 degrees, +-8 % of hand size, +-7 % size). Whole configuration:
    camera viewpoint yaw / pitch +-20 degrees and roll +-15 degrees about the wrist centroid, aspect
    stretch +-10 %, mirroring (other hand), landmark noise. No hand is ever removed.
    """
    p = {**REALISTIC, **overrides}
    N = len(left)
    L, R = left.astype(np.float32, copy=True), right.astype(np.float32, copy=True)
    pl, pr = present[:, 0].copy(), present[:, 1].copy()
    for H in (L, R):
        _hand_variation(H, rng, p["finger_len"], p["palm_width"], p["bend_deg"])
    _, size = _centre_and_size(L, R, pl, pr)
    both = pl & pr
    move_left = rng.random(N) < 0.5
    for H, m in ((L, both & move_left), (R, both & ~move_left)):
        if not m.any():
            continue
        th = np.radians(rng.uniform(-p["rel_hand_deg"], p["rel_hand_deg"], N)).astype(np.float32)
        ez = np.tile(np.eye(3, dtype=np.float32)[2], (N, 1))
        w = H[:, :1, :]
        moved = np.einsum("nij,nkj->nki", _rodrigues(ez, th), H - w)
        moved *= (1.0 + rng.uniform(-p["rel_hand_scale"], p["rel_hand_scale"], N)).astype(np.float32)[:, None, None]
        shift = np.zeros((N, 1, 3), np.float32)
        shift[:, 0, :2] = rng.normal(0, p["rel_hand_shift"], (N, 2)) * size[:, None]
        H[m] = (moved + w + shift)[m]
    rot = _euler(np.radians(rng.uniform(-p["yaw_deg"], p["yaw_deg"], N)),
                 np.radians(rng.uniform(-p["pitch_deg"], p["pitch_deg"], N)),
                 np.radians(rng.uniform(-p["roll_deg"], p["roll_deg"], N)))
    sx = (1.0 + rng.uniform(-p["x_scale"], p["x_scale"], N)).astype(np.float32)
    mirror = rng.random(N) < p["mirror_p"]
    L2, R2, pres = _global(L, R, pl, pr, rot, sx, mirror)
    _, size = _centre_and_size(L2, R2, pres[:, 0], pres[:, 1])
    for H, m in ((L2, pres[:, 0]), (R2, pres[:, 1])):
        H += rng.normal(0, 1, H.shape).astype(np.float32) * (p["noise"] * size)[:, None, None]
        H[~m] = 0
    return (L2, R2, pres, mirror) if return_mirror else (L2, R2, pres)


AUGMENTERS = {"basic": augment, "realistic": augment_realistic}


def geometric_transform(left: np.ndarray, right: np.ndarray, present: np.ndarray, mirror: bool = False,
                        roll_deg: float = 0.0, yaw_deg: float = 0.0, pitch_deg: float = 0.0):
    """Deterministic viewpoint change of real (aspect-corrected) landmarks: robustness checks only."""
    N = len(left)
    full = lambda v: np.full(N, np.radians(v), np.float32)  # noqa: E731
    return _global(left.astype(np.float32), right.astype(np.float32), present[:, 0], present[:, 1],
                   _euler(full(yaw_deg), full(pitch_deg), full(roll_deg)), np.ones(N, np.float32),
                   np.full(N, bool(mirror)))


def drop_one_hand(left: np.ndarray, right: np.ndarray, present: np.ndarray, rng: np.random.Generator):
    """Copies of two-hand detections with one hand (chosen at random) removed: what the camera sees
    when MediaPipe misses one hand of a two-handed sign. Used ONLY as 'not a complete sign' (_NONE)
    examples, never as examples of any sign."""
    both = present[:, 0] & present[:, 1]
    L, R, P = left[both].copy(), right[both].copy(), present[both].copy()
    drop_left = rng.random(len(L)) < 0.5
    L[drop_left] = 0
    P[drop_left, 0] = False
    R[~drop_left] = 0
    P[~drop_left, 1] = False
    return L, R, P, np.flatnonzero(both)


def features_from_arrays(left: np.ndarray, right: np.ndarray, present: np.ndarray, aspect: np.ndarray | float = 1.0,
                         cfg: FeatureConfig = HANDS_CONFIG) -> np.ndarray:
    seq = LandmarkSequence.empty(len(left))
    seq.left_hand[:], seq.right_hand[:] = left, right
    seq.present[:, PRESENT_LEFT], seq.present[:, PRESENT_RIGHT] = present[:, 0], present[:, 1]
    seq.meta["aspect"] = aspect
    return frame_features(seq, cfg)


def subset_classes(d: LandmarkData, keep: list[int]) -> LandmarkData:
    """Rows of the kept classes only, with labels renumbered 0..len(keep)-1 (order preserved)."""
    keep = sorted(int(c) for c in keep)
    rows = np.isin(d.y, keep)
    remap = np.full(len(d.glosses), -1, np.int64)
    remap[keep] = np.arange(len(keep))
    return LandmarkData(rel=d.rel[rows], y=remap[d.y[rows]], glosses=[d.glosses[c] for c in keep],
                        split=d.split[rows], n_hands=d.n_hands[rows], left=d.left[rows], right=d.right[rows],
                        present=d.present[rows], aspect=d.aspect[rows], hand_score=d.hand_score[rows])
