"""Canonical landmark data model shared by the browser client, the backend and the ML pipeline.

A *frame* is what one camera frame produces after MediaPipe landmark extraction. It is sent
as JSON by the client (never the camera image itself):

    {
      "t": 1712.5,                       # timestamp in milliseconds (monotonic, client clock)
      "left_hand":  [[x, y, z], ...21] | null,   # the SIGNER'S anatomical left hand
      "right_hand": [[x, y, z], ...21] | null,   # the SIGNER'S anatomical right hand
      "pose": [[x, y, z, visibility], ...33] | null,
      "face": [[x, y, z], ...478 | 468 | FACE_SUBSET size] | null
    }

Coordinates are MediaPipe normalized image coordinates (x, y in [0, 1], origin top-left; z is
relative depth). The client is responsible for resolving MediaPipe's handedness labels into the
signer's anatomical hands (see frontend/src/lib/landmarks.ts for the mirroring rule).

A *sequence* is a list of frames, stored as fixed-shape NumPy arrays with presence masks so that
missing landmarks never silently become fake data.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

HAND_POINTS = 21
POSE_POINTS = 33

# Face-mesh indices kept from MediaPipe's 468/478-point face mesh. Chosen to capture
# non-manual markers (brows, eyes, mouth, head pose) while keeping storage small.
# NOTE: these are image-space indices; MIRROR pairs are used when canonicalizing handedness.
FACE_SUBSET: tuple[int, ...] = (
    1,    # nose tip
    152,  # chin
    10,   # forehead (top of face oval)
    33,   # eye outer corner (image-left)
    133,  # eye inner corner (image-left)
    362,  # eye inner corner (image-right)
    263,  # eye outer corner (image-right)
    61,   # mouth corner (image-left)
    291,  # mouth corner (image-right)
    13,   # upper lip
    14,   # lower lip
    70,   # brow outer (image-left)
    105,  # brow mid (image-left)
    300,  # brow outer (image-right)
    334,  # brow mid (image-right)
    234,  # cheek / face edge (image-left)
    454,  # cheek / face edge (image-right)
)
FACE_POINTS = len(FACE_SUBSET)
# Positions (within FACE_SUBSET) that swap when the image is mirrored horizontally.
FACE_MIRROR_PAIRS: tuple[tuple[int, int], ...] = (
    (3, 6), (4, 5), (7, 8), (11, 13), (12, 14), (15, 16),
)
# Pose landmark pairs (MediaPipe Pose indices) that swap under horizontal mirroring.
POSE_MIRROR_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)

# Presence-mask column order.
PRESENT_LEFT, PRESENT_RIGHT, PRESENT_POSE, PRESENT_FACE = 0, 1, 2, 3

_COORD_MIN, _COORD_MAX = -1.0, 2.0  # tolerate slightly out-of-frame points, reject garbage


class LandmarkValidationError(ValueError):
    """Raised when a frame or sequence is structurally invalid."""


def _parse_points(raw: Any, n_points: int, n_dims: int) -> np.ndarray | None:
    """Parse a list of points; return None if missing or invalid (treated as not detected)."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != n_points or arr.shape[1] < n_dims:
        return None
    arr = arr[:, :n_dims]
    if not np.all(np.isfinite(arr)):
        return None
    xy = arr[:, :2]
    if np.any(xy < _COORD_MIN) or np.any(xy > _COORD_MAX):
        return None
    return arr


def _parse_face(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[1] < 3:
        return None
    if arr.shape[0] == FACE_POINTS:
        sub = arr[:, :3]
    elif arr.shape[0] >= 468:
        sub = arr[list(FACE_SUBSET), :3]
    else:
        return None
    if not np.all(np.isfinite(sub)):
        return None
    if np.any(sub[:, :2] < _COORD_MIN) or np.any(sub[:, :2] > _COORD_MAX):
        return None
    return sub


@dataclass
class LandmarkFrame:
    t: float
    left_hand: np.ndarray | None = None   # (21, 3)
    right_hand: np.ndarray | None = None  # (21, 3)
    pose: np.ndarray | None = None        # (33, 4)
    face: np.ndarray | None = None        # (FACE_POINTS, 3)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LandmarkFrame":
        if not isinstance(d, Mapping):
            raise LandmarkValidationError("frame must be an object")
        t = d.get("t", 0.0)
        try:
            t = float(t)
        except (TypeError, ValueError) as exc:
            raise LandmarkValidationError("frame.t must be a number") from exc
        if not math.isfinite(t):
            raise LandmarkValidationError("frame.t must be finite")
        pose = _parse_points(d.get("pose"), POSE_POINTS, 4)
        if pose is None:
            # Accept pose without visibility (x, y, z) by padding visibility=1.
            p3 = _parse_points(d.get("pose"), POSE_POINTS, 3)
            if p3 is not None:
                pose = np.concatenate([p3, np.ones((POSE_POINTS, 1), np.float32)], axis=1)
        return cls(
            t=t,
            left_hand=_parse_points(d.get("left_hand"), HAND_POINTS, 3),
            right_hand=_parse_points(d.get("right_hand"), HAND_POINTS, 3),
            pose=pose,
            face=_parse_face(d.get("face")),
        )

    @property
    def has_hands(self) -> bool:
        return self.left_hand is not None or self.right_hand is not None

    def to_dict(self) -> dict[str, Any]:
        def conv(a: np.ndarray | None):
            return None if a is None else a.round(5).tolist()

        return {
            "t": self.t,
            "left_hand": conv(self.left_hand),
            "right_hand": conv(self.right_hand),
            "pose": conv(self.pose),
            "face": conv(self.face),
        }


@dataclass
class LandmarkSequence:
    """Fixed-shape array representation of a list of frames with presence masks."""

    left_hand: np.ndarray   # (T, 21, 3)
    right_hand: np.ndarray  # (T, 21, 3)
    pose: np.ndarray        # (T, 33, 4)
    face: np.ndarray        # (T, FACE_POINTS, 3)
    present: np.ndarray     # (T, 4) bool  [left, right, pose, face]
    timestamps: np.ndarray  # (T,) float64 milliseconds
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.timestamps.shape[0])

    @classmethod
    def empty(cls, n: int = 0) -> "LandmarkSequence":
        return cls(
            left_hand=np.zeros((n, HAND_POINTS, 3), np.float32),
            right_hand=np.zeros((n, HAND_POINTS, 3), np.float32),
            pose=np.zeros((n, POSE_POINTS, 4), np.float32),
            face=np.zeros((n, FACE_POINTS, 3), np.float32),
            present=np.zeros((n, 4), bool),
            timestamps=np.zeros((n,), np.float64),
        )

    @classmethod
    def from_frames(cls, frames: Sequence[LandmarkFrame]) -> "LandmarkSequence":
        seq = cls.empty(len(frames))
        for i, f in enumerate(frames):
            seq.timestamps[i] = f.t
            if f.left_hand is not None:
                seq.left_hand[i] = f.left_hand
                seq.present[i, PRESENT_LEFT] = True
            if f.right_hand is not None:
                seq.right_hand[i] = f.right_hand
                seq.present[i, PRESENT_RIGHT] = True
            if f.pose is not None:
                seq.pose[i] = f.pose
                seq.present[i, PRESENT_POSE] = True
            if f.face is not None:
                seq.face[i] = f.face
                seq.present[i, PRESENT_FACE] = True
        return seq

    @classmethod
    def from_dicts(cls, frames: Iterable[Mapping[str, Any]]) -> "LandmarkSequence":
        return cls.from_frames([LandmarkFrame.from_dict(f) for f in frames])

    def frame(self, i: int) -> LandmarkFrame:
        p = self.present[i]
        return LandmarkFrame(
            t=float(self.timestamps[i]),
            left_hand=self.left_hand[i].copy() if p[PRESENT_LEFT] else None,
            right_hand=self.right_hand[i].copy() if p[PRESENT_RIGHT] else None,
            pose=self.pose[i].copy() if p[PRESENT_POSE] else None,
            face=self.face[i].copy() if p[PRESENT_FACE] else None,
        )

    def slice(self, start: int, stop: int) -> "LandmarkSequence":
        return LandmarkSequence(
            left_hand=self.left_hand[start:stop].copy(),
            right_hand=self.right_hand[start:stop].copy(),
            pose=self.pose[start:stop].copy(),
            face=self.face[start:stop].copy(),
            present=self.present[start:stop].copy(),
            timestamps=self.timestamps[start:stop].copy(),
            meta=dict(self.meta),
        )

    def hand_frame_count(self) -> int:
        return int(np.sum(self.present[:, PRESENT_LEFT] | self.present[:, PRESENT_RIGHT]))

    # ---- persistence -------------------------------------------------------------------
    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            left_hand=self.left_hand.astype(np.float32),
            right_hand=self.right_hand.astype(np.float32),
            pose=self.pose.astype(np.float32),
            face=self.face.astype(np.float32),
            present=self.present.astype(bool),
            timestamps=self.timestamps.astype(np.float64),
            face_subset=np.asarray(FACE_SUBSET, np.int32),
        )
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, data: bytes) -> "LandmarkSequence":
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            if "face_subset" in z and tuple(z["face_subset"].tolist()) != FACE_SUBSET:
                raise LandmarkValidationError(
                    "Sample was recorded with a different FACE_SUBSET; re-record or migrate it."
                )
            return cls(
                left_hand=z["left_hand"],
                right_hand=z["right_hand"],
                pose=z["pose"],
                face=z["face"],
                present=z["present"].astype(bool),
                timestamps=z["timestamps"],
            )


def mirror_sequence(seq: LandmarkSequence) -> LandmarkSequence:
    """Mirror horizontally: x -> 1 - x, swap left/right hands and lateral pose/face points.

    Used to canonicalize left-hand-dominant signers onto the right-dominant layout and,
    optionally, as a data augmentation.
    """
    out = LandmarkSequence(
        left_hand=seq.right_hand.copy(),
        right_hand=seq.left_hand.copy(),
        pose=seq.pose.copy(),
        face=seq.face.copy(),
        present=seq.present.copy(),
        timestamps=seq.timestamps.copy(),
        meta=dict(seq.meta),
    )
    out.present[:, [PRESENT_LEFT, PRESENT_RIGHT]] = seq.present[:, [PRESENT_RIGHT, PRESENT_LEFT]]
    for arr in (out.left_hand, out.right_hand, out.pose, out.face):
        arr[..., 0] = 1.0 - arr[..., 0]
    # restore zeros where not present (mirroring zeros would create fake 1.0 x-values)
    out.left_hand[~out.present[:, PRESENT_LEFT]] = 0
    out.right_hand[~out.present[:, PRESENT_RIGHT]] = 0
    out.pose[~out.present[:, PRESENT_POSE]] = 0
    out.face[~out.present[:, PRESENT_FACE]] = 0
    for a, b in POSE_MIRROR_PAIRS:
        out.pose[:, [a, b]] = out.pose[:, [b, a]]
    for a, b in FACE_MIRROR_PAIRS:
        out.face[:, [a, b]] = out.face[:, [b, a]]
    return out
