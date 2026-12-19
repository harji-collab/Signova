"""Synthetic landmark generators FOR TESTS ONLY.

These produce geometrically plausible MediaPipe-shaped landmarks (a wrist, five finger rays,
shoulders) so the pipeline can be exercised end-to-end. They are not sign language data and
are never written to the real dataset directory or presented as recognition results.
"""
from __future__ import annotations

import math

import numpy as np

FINGER_BASES = [1, 5, 9, 13, 17]
FINGER_ANGLES = [-60, -25, -5, 15, 35]  # degrees from vertical (up)


def hand(cx: float, cy: float, curls: list[float], size: float = 0.08, rot_deg: float = 0.0,
         rng: np.random.Generator | None = None, noise: float = 0.002) -> list[list[float]]:
    """21 points. curls[i] in [0,1]: 0 = finger extended, 1 = fully curled."""
    pts = np.zeros((21, 3), np.float32)
    pts[0] = (cx, cy, 0.0)
    rot = math.radians(rot_deg)
    for f, (base, ang, curl) in enumerate(zip(FINGER_BASES, FINGER_ANGLES, curls)):
        a = math.radians(ang) + rot
        direction = np.array([math.sin(a), -math.cos(a)], np.float32)
        palm_len = size * (0.6 if f == 0 else 1.0)
        mcp = np.array([cx, cy]) + direction * palm_len
        pts[base, :2] = mcp
        seg = size * 0.35
        d = direction.copy()
        p = mcp.copy()
        for j in range(1, 4):
            bend = math.radians(70 * curl)
            c, s = math.cos(bend), math.sin(bend)
            d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]], np.float32)
            p = p + d * seg
            pts[base + j, :2] = p
            pts[base + j, 2] = -0.01 * j * curl
    if rng is not None:
        pts[:, :2] += rng.normal(0, noise, size=(21, 2))
    return pts.round(5).tolist()


def pose(rng: np.random.Generator | None = None) -> list[list[float]]:
    p = np.zeros((33, 4), np.float32)
    p[:, 3] = 0.9
    p[:, :2] = 0.5
    p[0, :2] = (0.5, 0.25)
    p[11, :2] = (0.62, 0.45)   # image-right = signer's left shoulder
    p[12, :2] = (0.38, 0.45)
    p[13, :2] = (0.68, 0.62)
    p[14, :2] = (0.32, 0.62)
    p[15, :2] = (0.66, 0.75)
    p[16, :2] = (0.34, 0.75)
    if rng is not None:
        p[:, :2] += rng.normal(0, 0.002, size=(33, 2))
    return p.round(5).tolist()


SHAPES = {
    "A": [1.0, 1.0, 1.0, 1.0, 1.0],
    "B": [0.0, 0.0, 0.0, 0.0, 0.0],
    "C": [0.5, 0.5, 0.5, 0.5, 0.5],
    "D": [1.0, 0.0, 1.0, 1.0, 1.0],
}


def static_frames(shape: str, n: int = 12, rng: np.random.Generator | None = None, t0: float = 0.0,
                  cx: float = 0.4, cy: float = 0.4) -> list[dict]:
    rng = rng or np.random.default_rng(0)
    return [{"t": t0 + i * 33.3, "right_hand": hand(cx, cy, SHAPES[shape], rng=rng), "left_hand": None,
             "pose": pose(rng), "face": None} for i in range(n)]


def dynamic_frames(pattern: str, n: int = 30, rng: np.random.Generator | None = None, t0: float = 0.0) -> list[dict]:
    """'wave': horizontal oscillation; 'circle': circular path; 'down': vertical sweep."""
    rng = rng or np.random.default_rng(0)
    out = []
    for i in range(n):
        u = i / (n - 1)
        if pattern == "wave":
            cx, cy = 0.4 + 0.12 * math.sin(4 * math.pi * u), 0.35
        elif pattern == "circle":
            cx, cy = 0.4 + 0.1 * math.cos(2 * math.pi * u), 0.4 + 0.1 * math.sin(2 * math.pi * u)
        else:
            cx, cy = 0.4, 0.25 + 0.3 * u
        out.append({"t": t0 + i * 33.3, "right_hand": hand(cx, cy, SHAPES["B"], rng=rng), "left_hand": None,
                    "pose": pose(rng), "face": None})
    return out


def empty_frames(n: int, t0: float = 0.0) -> list[dict]:
    return [{"t": t0 + i * 33.3, "right_hand": None, "left_hand": None, "pose": pose(), "face": None}
            for i in range(n)]
