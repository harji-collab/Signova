"""Feature extraction: raw landmark sequences -> normalized model inputs.

This module is the single source of truth for features. The training scripts and the live
recognition engine both call it, so training/serving skew cannot happen.

Per-frame features (canonicalized so the DOMINANT hand is always in slot 0):

  for each hand slot (dominant, non-dominant)                      68 each
    present flag                                                    1
    hand shape: 20 points relative to wrist / hand size             60
    wrist position relative to shoulder centre / shoulder width     3
    palm normal (unit vector)                                       3
    hand size / shoulder width (proxy for distance to camera)       1
  pose (optional): present + 7 upper-body points (x, y) rel. body   15
  hand-to-face (optional): index fingertip rel. nose, per slot      6
  face (optional): present + FACE_POINTS * 3 rel. nose / face size  1 + 51
  inter-hand vector (dominant wrist - non-dominant wrist)           3

Missing parts are zero-filled and flagged by their presence feature, never interpolated
into fake landmarks.

FeatureConfig(aspect_correct=True) (body reference): x and z of every landmark are first
multiplied by the image aspect ratio (width / height, seq.meta["aspect"]), exactly like the
hands-only reference does. MediaPipe normalises x by width and y by height, so without this a
16:9 video and a 4:3 webcam give the same movement different shapes. Used by the dynamic
expression models (HELLO / THANK_YOU / NEED_WATER), which mix imported videos and webcam takes.

HANDS-ONLY reference frame (FeatureConfig(reference="hands")) - for models trained on data
without a visible body (e.g. close-up hand photographs). Nothing depends on pose or face, so
the same features are computed for a cropped training image and a full webcam frame:

  coordinates are first aspect-corrected (x, z multiplied by image width/height, taken from
  seq.meta["aspect"], default 1.0) so hand geometry is not distorted by non-square frames.
  hand slots are ordered SPATIALLY (slot 0 = the image-left hand, or the only hand), which does
  not depend on handedness classification. For each slot (68):
    present, 20-point shape rel. wrist / own hand size (60), wrist position relative to the
    centroid of the visible wrists / mean hand size (3, z = 0), palm normal (3),
    hand size / mean hand size (1)
  inter-hand vector slot0 wrist - slot1 wrist, / mean hand size                3
  contact block: slot1 fingertips rel. slot0 wrist / slot0 size, and vice versa 20
  -> 159 values. The two hands are never normalized independently of each other: their
  relative position, relative size and fingertip-to-hand offsets are kept explicitly.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from .landmarks import (
    FACE_POINTS,
    PRESENT_FACE,
    PRESENT_LEFT,
    PRESENT_POSE,
    PRESENT_RIGHT,
    LandmarkSequence,
    mirror_sequence,
)

FEATURE_SCHEMA_VERSION = 1

POSE_UPPER_BODY = (0, 11, 12, 13, 14, 15, 16)  # nose, shoulders, elbows, wrists
_DEFAULT_BODY_SCALE = 0.25  # fallback shoulder width (normalized image units) when pose missing
_EPS = 1e-6

HAND_SLOT_DIM = 68
CONTACT_DIM = 20
FINGERTIPS = (4, 8, 12, 16, 20)
Reference = Literal["body", "hands"]


@dataclass(frozen=True)
class FeatureConfig:
    use_pose: bool = True
    use_face: bool = True
    sequence_length: int = 32          # dynamic gestures are resampled to this many steps
    include_velocity: bool = True      # append temporal derivatives of hand features
    static_window: int = 8             # frames averaged for one static prediction
    reference: Reference = "body"      # "hands": hands-only features (see module docstring)
    aspect_correct: bool = False       # body reference: undo per-axis normalisation (module docstring)

    @property
    def frame_dim(self) -> int:
        if self.reference == "hands":
            return 2 * HAND_SLOT_DIM + 3 + CONTACT_DIM
        d = 2 * HAND_SLOT_DIM + 3
        if self.use_pose:
            d += 1 + 2 * len(POSE_UPPER_BODY)
        if self.use_face:
            d += 6 + 1 + FACE_POINTS * 3
        return d

    @property
    def static_dim(self) -> int:
        return self.frame_dim

    @property
    def dynamic_dim(self) -> int:
        return self.frame_dim + (2 * HAND_SLOT_DIM if self.include_velocity else 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.reference == "body":
            d.pop("reference")  # keeps fingerprints of body-reference models unchanged
        if not self.aspect_correct:
            d.pop("aspect_correct")  # same: models trained before the option keep their fingerprint
        d["schema_version"] = FEATURE_SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        d = dict(d)
        version = d.pop("schema_version", FEATURE_SCHEMA_VERSION)
        if version != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Model was trained with feature schema v{version}, runtime is v{FEATURE_SCHEMA_VERSION}."
            )
        return cls(**d)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


DominantHand = Literal["right", "left"]


def canonicalize(seq: LandmarkSequence, dominant_hand: DominantHand = "right") -> LandmarkSequence:
    """Mirror left-dominant signers so the dominant hand always lands in the 'right' slot."""
    return mirror_sequence(seq) if dominant_hand == "left" else seq


def _body_frame(seq: LandmarkSequence) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame body anchor (shoulder centre, (T,3)) and scale (shoulder width, (T,))."""
    T = len(seq)
    anchor = np.tile(np.array([0.5, 0.5, 0.0], np.float32), (T, 1))
    scale = np.full((T,), _DEFAULT_BODY_SCALE, np.float32)
    has_pose = seq.present[:, PRESENT_POSE]
    if np.any(has_pose):
        ls, rs = seq.pose[:, 11, :3], seq.pose[:, 12, :3]
        centre = (ls + rs) / 2.0
        width = np.linalg.norm((ls - rs)[:, :2], axis=1)
        ok = has_pose & (width > 0.02)
        anchor[ok] = centre[ok]
        anchor[ok, 2] = 0.0  # pose z is a different depth scale than hand z
        scale[ok] = width[ok]
    return anchor, scale


def _hand_slot(hand: np.ndarray, present: np.ndarray, anchor: np.ndarray, body_scale: np.ndarray) -> np.ndarray:
    """hand: (T,21,3) -> (T, HAND_SLOT_DIM)."""
    T = hand.shape[0]
    out = np.zeros((T, HAND_SLOT_DIM), np.float32)
    if not np.any(present):
        return out
    wrist = hand[:, 0, :]
    rel = hand - wrist[:, None, :]
    size = np.linalg.norm(rel[:, 9, :2], axis=1)  # wrist -> middle-finger MCP
    size = np.maximum(size, _EPS)
    shape = (rel[:, 1:, :] / size[:, None, None]).reshape(T, 60)
    pos = (wrist - anchor) / body_scale[:, None]
    pos[:, 2] = wrist[:, 2] * 0.0  # MediaPipe wrist z is ~0 by definition; keep slot for layout
    v1 = rel[:, 5, :]
    v2 = rel[:, 17, :]
    normal = np.cross(v1, v2)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), _EPS)
    rel_size = (size / body_scale)[:, None]
    feats = np.concatenate([np.ones((T, 1), np.float32), shape, pos, normal, rel_size], axis=1)
    out[present] = feats[present]
    return out


def _aspect(seq: LandmarkSequence) -> np.ndarray:
    """Per-frame image aspect ratio (width / height) from seq.meta["aspect"] (scalar or (T,))."""
    a = np.asarray(seq.meta.get("aspect", 1.0), np.float32)
    a = np.broadcast_to(a, (len(seq),)).astype(np.float32)
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("invalid aspect ratio")
    return a


def aspect_corrected(seq: LandmarkSequence) -> LandmarkSequence:
    """Copy of `seq` with x and z of hands, pose and face multiplied by the image aspect ratio.

    Afterwards one unit is the image height on both axes, so geometry is the same for any
    camera or video shape. Absent parts stay zero.
    """
    asp = _aspect(seq)
    out = seq.slice(0, len(seq))
    for arr in (out.left_hand, out.right_hand, out.pose, out.face):
        arr[..., 0] *= asp.reshape((-1,) + (1,) * (arr.ndim - 2))
        arr[..., 2] *= asp.reshape((-1,) + (1,) * (arr.ndim - 2))
    out.meta["aspect"] = 1.0
    return out


def _hands_frame_features(seq: LandmarkSequence) -> np.ndarray:
    T = len(seq)
    asp = _aspect(seq)[:, None, None]
    corr = np.array([1.0, 0.0, 1.0], np.float32)[None, None, :] * (asp - 1.0) + 1.0  # scale x and z
    L = seq.left_hand * corr
    R = seq.right_hand * corr
    pl, pr = seq.present[:, PRESENT_LEFT], seq.present[:, PRESENT_RIGHT]
    first_is_r = pr & (~pl | (R[:, 0, 0] <= L[:, 0, 0]))
    h0 = np.where(first_is_r[:, None, None], R, L)
    h1 = np.where(first_is_r[:, None, None], L, R)
    p0 = pl | pr
    p1 = pl & pr

    def geom(h):
        rel = h - h[:, :1, :]
        size = np.maximum(np.linalg.norm(rel[:, 9, :2], axis=1), _EPS)
        shape = (rel[:, 1:, :] / size[:, None, None]).reshape(T, 60)
        normal = np.cross(rel[:, 5, :], rel[:, 17, :])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), _EPS)
        return size, shape, normal

    s0, shape0, n0 = geom(h0)
    s1, shape1, n1 = geom(h1)
    cnt = p0.astype(np.float32) + p1.astype(np.float32)
    ref = np.where(cnt > 0, (s0 * p0 + s1 * p1) / np.maximum(cnt, 1), 1.0)
    centroid = (h0[:, 0, :] * p0[:, None] + h1[:, 0, :] * p1[:, None]) / np.maximum(cnt, 1)[:, None]

    def slot(h, present, size, shape, normal):
        pos = (h[:, 0, :] - centroid) / ref[:, None]
        pos[:, 2] = 0.0
        f = np.concatenate([np.ones((T, 1), np.float32), shape, pos, normal, (size / ref)[:, None]], axis=1)
        return np.where(present[:, None], f, 0.0)

    inter = np.where(p1[:, None], (h0[:, 0, :] - h1[:, 0, :]) / ref[:, None], 0.0)
    inter[:, 2] = 0.0
    tips = list(FINGERTIPS)
    c01 = ((h1[:, tips, :2] - h0[:, None, 0, :2]) / s0[:, None, None]).reshape(T, 10)
    c10 = ((h0[:, tips, :2] - h1[:, None, 0, :2]) / s1[:, None, None]).reshape(T, 10)
    contact = np.where(p1[:, None], np.concatenate([c01, c10], axis=1), 0.0)
    feats = np.concatenate([slot(h0, p0, s0, shape0, n0), slot(h1, p1, s1, shape1, n1), inter, contact],
                           axis=1).astype(np.float32)
    np.clip(feats, -10.0, 10.0, out=feats)
    return feats


def frame_features(seq: LandmarkSequence, cfg: FeatureConfig) -> np.ndarray:
    """(T, frame_dim) per-frame features. `seq` must already be canonicalized."""
    T = len(seq)
    if T == 0:
        return np.zeros((0, cfg.frame_dim), np.float32)
    if cfg.reference == "hands":
        feats = _hands_frame_features(seq)
        assert feats.shape[1] == cfg.frame_dim, (feats.shape, cfg.frame_dim)
        return feats
    if cfg.aspect_correct:
        seq = aspect_corrected(seq)
    anchor, scale = _body_frame(seq)
    dom_present = seq.present[:, PRESENT_RIGHT]
    non_present = seq.present[:, PRESENT_LEFT]
    dom = _hand_slot(seq.right_hand, dom_present, anchor, scale)
    non = _hand_slot(seq.left_hand, non_present, anchor, scale)
    parts = [dom, non]

    if cfg.use_pose:
        pose_present = seq.present[:, PRESENT_POSE]
        pts = seq.pose[:, POSE_UPPER_BODY, :2]
        rel = (pts - anchor[:, None, :2]) / scale[:, None, None]
        pose_feat = np.concatenate([pose_present[:, None].astype(np.float32), rel.reshape(T, -1)], axis=1)
        pose_feat[~pose_present] = 0
        parts.append(pose_feat.astype(np.float32))

    if cfg.use_face:
        face_present = seq.present[:, PRESENT_FACE]
        nose = seq.face[:, 0, :]
        face_w = np.linalg.norm((seq.face[:, 15, :2] - seq.face[:, 16, :2]), axis=1)
        face_w = np.maximum(face_w, _EPS)
        h2f = np.zeros((T, 6), np.float32)
        for k, (hand, hp) in enumerate(((seq.right_hand, dom_present), (seq.left_hand, non_present))):
            ok = hp & face_present
            tip = hand[:, 8, :]
            v = (tip - nose) / face_w[:, None]
            v[:, 2] = 0.0  # depth of face mesh and hands are not on a common scale
            h2f[ok, 3 * k: 3 * k + 3] = v[ok]
        face_rel = ((seq.face - nose[:, None, :]) / face_w[:, None, None]).reshape(T, -1)
        face_feat = np.concatenate([face_present[:, None].astype(np.float32), face_rel], axis=1)
        face_feat[~face_present] = 0
        parts.extend([h2f, face_feat.astype(np.float32)])

    inter = np.zeros((T, 3), np.float32)
    both = dom_present & non_present
    if np.any(both):
        d = (seq.right_hand[:, 0, :] - seq.left_hand[:, 0, :]) / scale[:, None]
        d[:, 2] = 0.0
        inter[both] = d[both]
    parts.append(inter)

    feats = np.concatenate(parts, axis=1).astype(np.float32)
    np.clip(feats, -10.0, 10.0, out=feats)  # bound outliers from tracking glitches
    assert feats.shape[1] == cfg.frame_dim, (feats.shape, cfg.frame_dim)
    return feats


def static_features(seq: LandmarkSequence, cfg: FeatureConfig, dominant_hand: DominantHand = "right") -> np.ndarray:
    """One vector for a (short) held gesture: mean of per-frame features over frames with hands.

    Raises ValueError if the sequence contains no hand.
    """
    seq = canonicalize(seq, dominant_hand)
    hands = seq.present[:, PRESENT_LEFT] | seq.present[:, PRESENT_RIGHT]
    if not np.any(hands):
        raise ValueError("no hand landmarks in sequence")
    feats = frame_features(seq, cfg)[hands]
    window = feats[-cfg.static_window:] if cfg.static_window > 0 else feats
    return window.mean(axis=0).astype(np.float32)


def resample(x: np.ndarray, length: int) -> np.ndarray:
    """Linear interpolation of a (T, D) sequence to (length, D) along the time axis."""
    T = x.shape[0]
    if T == 0:
        return np.zeros((length, x.shape[1]), np.float32)
    if T == 1:
        return np.repeat(x, length, axis=0).astype(np.float32)
    src = np.linspace(0.0, T - 1, num=length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (src - lo)[:, None]
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


def trim_to_hands(seq: LandmarkSequence) -> LandmarkSequence:
    hands = seq.present[:, PRESENT_LEFT] | seq.present[:, PRESENT_RIGHT]
    idx = np.flatnonzero(hands)
    if idx.size == 0:
        return seq.slice(0, 0)
    return seq.slice(int(idx[0]), int(idx[-1]) + 1)


def dynamic_features(seq: LandmarkSequence, cfg: FeatureConfig, dominant_hand: DominantHand = "right") -> np.ndarray:
    """(sequence_length, dynamic_dim) features for a dynamic gesture segment."""
    seq = trim_to_hands(canonicalize(seq, dominant_hand))
    if len(seq) < 2:
        raise ValueError("dynamic gesture needs at least 2 frames with hands")
    f = resample(frame_features(seq, cfg), cfg.sequence_length)
    if cfg.include_velocity:
        hands = f[:, : 2 * HAND_SLOT_DIM]
        vel = np.diff(hands, axis=0, prepend=hands[:1])
        f = np.concatenate([f, vel], axis=1)
    return f.astype(np.float32)


def motion_energy(seq: LandmarkSequence, stride: int = 3) -> np.ndarray:
    """Per-frame hand speed in shoulder-widths per second (T,). Early frames and gaps get 0.

    Mean displacement of wrist + 5 fingertips across both hands between frame i and frame
    i - stride, divided by the elapsed time. Using a stride > 1 separates real movement (which
    accumulates over frames) from landmark jitter (which does not), and dividing by time makes
    thresholds independent of camera FPS.
    """
    T = len(seq)
    energy = np.zeros((T,), np.float32)
    k = max(1, min(stride, T - 1))
    if T < 2:
        return energy
    _, scale = _body_frame(seq)
    keypts = [0, 4, 8, 12, 16, 20]
    total = np.zeros((T - k,), np.float32)
    count = np.zeros((T - k,), np.float32)
    for hand, col in ((seq.right_hand, PRESENT_RIGHT), (seq.left_hand, PRESENT_LEFT)):
        p = seq.present[:, col]
        both = p[k:] & p[:-k]
        d = np.linalg.norm(hand[k:, keypts, :2] - hand[:-k, keypts, :2], axis=2).mean(axis=1)
        total += np.where(both, d, 0.0)
        count += both.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.where(count > 0, total / np.maximum(count, 1), 0.0) / scale[k:]
    dt = np.clip((seq.timestamps[k:] - seq.timestamps[:-k]) / 1000.0, 1.0 / 120.0, 1.0)
    energy[k:] = e / dt
    return energy
