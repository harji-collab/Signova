"""Real-time sign recognition engine (transport-independent, deterministic, unit-testable).

Pipeline per incoming landmark frame:

  1. Hand presence / rest-zone check  -> "no_hands" / "resting" (no prediction is ever made
     without hands, so the system cannot emit random tokens on an empty scene).
  2. Motion estimation (shoulder-widths per second, EMA-smoothed).
  3. Segmentation state machine:
       * HOLD    : hands still for `static_hold_frames`  -> static classifier (once per hold)
       * MOVE    : significant motion followed by stillness / hands-down / max length
                   -> dynamic classifier on the moving segment
  4. Temporal smoothing: static probabilities are averaged over the hold window frames;
     dynamic sequences are resampled and classified as a whole.
  5. Decision with temperature-calibrated probabilities:
       accepted   p >= accept_threshold and margin >= min_margin
       uncertain  p >= uncertain_threshold   -> requires explicit user confirmation
       unknown    otherwise                  -> rejected, never added to the sentence
     plus reserved "_NONE" (non-sign) class and validated-vocabulary filtering.
  6. Duplicate suppression: the same gloss is not emitted twice within
     `duplicate_window_ms` unless the hands were lowered (reset) in between.
  7. Static safety rules (guard_static): unknown-sign gate (if the model ships ood.npz),
     two-handed-sign-with-one-hand rejection, and hold-window agreement (`min_agreement`).

Hands-only models (FeatureConfig.reference == "hands") need the camera aspect ratio
(width/height) to undo MediaPipe's per-axis normalisation; it is set per session
(`camera_aspect`, from the WebSocket `?aspect=` query or a `configure` message).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import numpy as np

from ml.models.classifier import GestureClassifier
from ml.preprocessing.features import dynamic_features, motion_energy, static_features
from ml.preprocessing.landmarks import LandmarkFrame, LandmarkSequence
from ml.vocabulary import NONE_LABEL

Status = Literal["accepted", "uncertain", "unknown", "no_hands", "model_unavailable"]
SPEED_STRIDE = 3  # frames between the two samples used for hand speed (jitter-robust)


@dataclass
class EngineConfig:
    accept_threshold: float = 0.85
    uncertain_threshold: float = 0.55
    min_margin: float = 0.20
    require_confirmation: bool = False
    duplicate_window_ms: int = 1500
    still_speed: float = 0.35
    moving_speed: float = 0.8
    static_hold_frames: int = 8
    dynamic_min_frames: int = 10
    dynamic_max_frames: int = 90
    end_hold_frames: int = 4
    no_hand_frames: int = 4
    inference_interval_ms: int = 100
    min_moving_frames: int = 3
    speed_ema: float = 0.5
    static_hold_ms: int = 0         # hold must also last this long before a static sign is classified
    min_agreement: float = 0.6      # fraction of hold sub-windows whose top class must agree

    @classmethod
    def from_settings(cls, s) -> "EngineConfig":
        return cls(**{k: getattr(s, k) for k in cls.__dataclass_fields__ if hasattr(s, k)})


@dataclass
class Decision:
    status: Status
    gloss: Optional[str] = None
    confidence: Optional[float] = None
    margin: Optional[float] = None
    alternatives: list[dict] = field(default_factory=list)
    model_kind: Optional[str] = None
    model_id: Optional[str] = None
    reason: str = ""
    latency_ms: Optional[float] = None
    t: float = 0.0

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "gloss": self.gloss,
            "confidence": None if self.confidence is None else round(self.confidence, 4),
            "margin": None if self.margin is None else round(self.margin, 4),
            "alternatives": self.alternatives,
            "model_kind": self.model_kind,
            "model_id": self.model_id,
            "reason": self.reason,
            "latency_ms": None if self.latency_ms is None else round(self.latency_ms, 3),
        }


def decide(
    probs: np.ndarray,
    clf: GestureClassifier,
    cfg: EngineConfig,
    is_allowed: Callable[[str], bool],
    threshold_offset: float = 0.0,
) -> Decision:
    """Turn calibrated class probabilities into an accepted / uncertain / unknown decision."""
    labels = clf.labels
    # Remove labels that are not currently usable (e.g. un-validated after training) and
    # renormalize, so a disallowed class can never be emitted.
    allowed_mask = np.array([lab == NONE_LABEL or is_allowed(lab) for lab in labels], bool)
    p = np.where(allowed_mask, probs, 0.0)
    total = float(p.sum())
    if total <= 0:
        return Decision("unknown", reason="no allowed labels in model", model_kind=clf.kind, model_id=clf.model_id)
    p = p / total
    order = np.argsort(-p)
    top, second = int(order[0]), (int(order[1]) if len(order) > 1 else None)
    p1 = float(p[top])
    p2 = float(p[second]) if second is not None else 0.0
    alts = [
        {"gloss": labels[i], "probability": round(float(p[i]), 4)}
        for i in order[:4]
        if labels[i] != NONE_LABEL and p[i] > 0.01
    ]
    base = dict(model_kind=clf.kind, model_id=clf.model_id, confidence=p1, margin=p1 - p2, alternatives=alts)
    if labels[top] == NONE_LABEL:
        return Decision("unknown", gloss=None, reason="non-sign / resting gesture", **base)
    accept = min(0.99, cfg.accept_threshold + threshold_offset)
    uncertain = min(accept, max(0.05, cfg.uncertain_threshold + threshold_offset))
    if p1 >= accept and (p1 - p2) >= cfg.min_margin and not cfg.require_confirmation:
        return Decision("accepted", gloss=labels[top], reason="high confidence", **base)
    if p1 >= uncertain:
        why = "confirmation required by settings" if cfg.require_confirmation and p1 >= accept else "low confidence or ambiguous"
        return Decision("uncertain", gloss=labels[top], reason=why, **base)
    return Decision("unknown", gloss=None, reason=f"confidence {p1:.2f} below threshold {uncertain:.2f}", **base)


class RecognitionEngine:
    def __init__(
        self,
        cfg: EngineConfig,
        static_clf: GestureClassifier | None,
        dynamic_clf: GestureClassifier | None,
        is_allowed: Callable[[str], bool],
        dominant_hand: str = "right",
        rest_zone_y: float | None = None,
        threshold_offset: float = 0.0,
        camera_aspect: float = 1.0,
    ):
        self.cfg = cfg
        self.camera_aspect = camera_aspect
        self.static_clf = static_clf
        self.dynamic_clf = dynamic_clf
        self.is_allowed = is_allowed
        self.dominant_hand = dominant_hand
        self.rest_zone_y = rest_zone_y
        self.threshold_offset = threshold_offset
        self.state: str = "no_hands"
        self.inference_count = 0
        self.hand_resets = 0  # times the hands were lowered / left the frame (word boundary for speech)
        self._prev: LandmarkFrame | None = None
        self._speed = 0.0
        self.reset()

    # ---- state management ---------------------------------------------------------------
    def reset(self) -> None:
        self._seg: deque[LandmarkFrame] = deque(maxlen=self.cfg.dynamic_max_frames)
        self._seg_speeds: deque[float] = deque(maxlen=self.cfg.dynamic_max_frames)
        self._no_hand = 0
        self._still = 0
        self._hold_start_t = 0.0
        self._moving_frames = 0
        self._static_done_in_hold = False
        self._last_infer_t = -1e18
        self._last_emit: tuple[str, float] | None = None
        self._reset_since_emit = True
        self._prev = None
        self._speed = 0.0
        self._recent: deque[LandmarkFrame] = deque(maxlen=SPEED_STRIDE + 1)

    def _start_new_segment(self, keep_last: int = 0) -> None:
        kept = list(self._seg)[-keep_last:] if keep_last else []
        kept_s = list(self._seg_speeds)[-keep_last:] if keep_last else []
        self._seg.clear()
        self._seg_speeds.clear()
        self._seg.extend(kept)
        self._seg_speeds.extend(kept_s)
        self._moving_frames = 0

    def _is_resting(self, f: LandmarkFrame) -> bool:
        if self.rest_zone_y is None:
            return False
        wrists = [h[0, 1] for h in (f.left_hand, f.right_hand) if h is not None]
        return bool(wrists) and all(y >= self.rest_zone_y for y in wrists)

    def _frame_speed(self, f: LandmarkFrame) -> float:
        """Speed between this frame and the active frame SPEED_STRIDE frames back (see motion_energy)."""
        self._recent.append(f)
        if len(self._recent) < 2:
            return 0.0
        seq = LandmarkSequence.from_frames([self._recent[0], f])
        return float(motion_energy(seq, stride=1)[1])

    # ---- main entry point -----------------------------------------------------------------
    def process(self, f: LandmarkFrame) -> list[Decision]:
        out: list[Decision] = []
        active = f.has_hands and not self._is_resting(f)
        if not active:
            self._no_hand += 1
            if self._no_hand == self.cfg.no_hand_frames:
                d = self._finalize_dynamic(f.t, reason="hands lowered")
                if d:
                    out.append(d)
                self._start_new_segment()
                self._reset_since_emit = True
                self._static_done_in_hold = False
                self._still = 0
                self.hand_resets += 1
            if self._no_hand >= self.cfg.no_hand_frames or not self._seg:
                self.state = "resting" if f.has_hands else "no_hands"
            self._prev = None
            self._speed = 0.0
            self._recent.clear()
            return out

        self._no_hand = 0
        inst = self._frame_speed(f)
        a = self.cfg.speed_ema
        self._speed = a * inst + (1 - a) * self._speed
        self._prev = f
        self._seg.append(f)
        self._seg_speeds.append(self._speed)

        if self._speed >= self.cfg.moving_speed:
            self.state = "moving"
            self._moving_frames += 1
            self._still = 0
            self._static_done_in_hold = False
        elif self._speed <= self.cfg.still_speed:
            if self._still == 0:
                self._hold_start_t = f.t
            self._still += 1
            self.state = "holding" if self._still >= 2 else "tracking"
        else:
            self._still = 0
            self.state = "tracking"

        # (a) a movement just ended in a hold -> classify the dynamic segment
        if self._moving_frames >= self.cfg.min_moving_frames and self._still >= self.cfg.end_hold_frames:
            d = self._finalize_dynamic(f.t, reason="movement ended", trim_tail=self._still - 1)
            if d:
                out.append(d)
            self._start_new_segment(keep_last=self._still)
        # (b) maximum segment length reached while moving
        elif len(self._seg) >= self.cfg.dynamic_max_frames and self._moving_frames >= self.cfg.min_moving_frames:
            d = self._finalize_dynamic(f.t, reason="max segment length")
            if d:
                out.append(d)
            self._start_new_segment()
        # (c) a fresh hold -> static classification once per hold
        elif (
            self._still >= self.cfg.static_hold_frames
            and (f.t - self._hold_start_t) >= self.cfg.static_hold_ms
            and not self._static_done_in_hold
            and self._moving_frames < self.cfg.min_moving_frames
        ):
            if f.t - self._last_infer_t >= self.cfg.inference_interval_ms:
                d = self._classify_static(f.t)
                if d:
                    out.append(d)
                self._static_done_in_hold = True
        return out

    # ---- classification ---------------------------------------------------------------------
    def _emit_filter(self, d: Decision, t: float) -> Decision | None:
        """Duplicate prevention for emitted glosses (accepted or uncertain)."""
        if d.status in ("accepted", "uncertain") and d.gloss:
            if (
                self._last_emit
                and self._last_emit[0] == d.gloss
                and not self._reset_since_emit
                and (t - self._last_emit[1]) < self.cfg.duplicate_window_ms
            ):
                return None
            self._last_emit = (d.gloss, t)
            self._reset_since_emit = False
        d.t = t
        return d

    def _classify_static(self, t: float) -> Decision | None:
        clf = self.static_clf
        if clf is None:
            return Decision("model_unavailable", model_kind="static", reason="no deployed static model", t=t)
        frames = list(self._seg)[-self.cfg.static_hold_frames:]
        seq = self._sequence(frames)
        t0 = time.perf_counter()
        try:
            # temporal smoothing: average calibrated probabilities over the hold window
            n = len(frames)
            w = max(2, min(clf.feature_config.static_window, n))
            probs, xs = [], []
            for end in range(w, n + 1, max(1, w // 2)):
                x = static_features(seq.slice(end - w, end), clf.feature_config, self.dominant_hand)
                xs.append(x)
                probs.append(clf.predict_proba(x))
            p = np.mean(probs, axis=0)
        except ValueError as exc:
            return Decision("unknown", reason=f"feature extraction failed: {exc}", model_kind="static", t=t)
        self._last_infer_t = t
        self.inference_count += 1
        d = decide(p, clf, self.cfg, self.is_allowed, self.threshold_offset)
        d = self._guard_static(d, clf, probs, xs, seq)
        d.latency_ms = (time.perf_counter() - t0) * 1000
        return self._emit_filter(d, t)

    def _sequence(self, frames: list[LandmarkFrame]) -> LandmarkSequence:
        seq = LandmarkSequence.from_frames(frames)
        seq.meta["aspect"] = self.camera_aspect
        return seq

    def _guard_static(self, d: Decision, clf, probs: list, xs: list, seq: LandmarkSequence) -> Decision:
        """Extra rejection rules on top of calibrated thresholds (see module docstring)."""
        return guard_static(d, clf, probs, xs, seq, self.cfg)

    def _finalize_dynamic(self, t: float, reason: str, trim_tail: int = 0) -> Decision | None:
        frames = list(self._seg)
        if trim_tail > 0:
            frames = frames[:-trim_tail] if trim_tail < len(frames) else frames
        if self._moving_frames < self.cfg.min_moving_frames or len(frames) < self.cfg.dynamic_min_frames:
            return None
        clf = self.dynamic_clf
        if clf is None:
            return Decision("model_unavailable", model_kind="dynamic", reason="no deployed dynamic model", t=t)
        t0 = time.perf_counter()
        try:
            x = dynamic_features(self._sequence(frames), clf.feature_config, self.dominant_hand)
            p = clf.predict_proba(x)
        except ValueError as exc:
            return Decision("unknown", reason=f"feature extraction failed: {exc}", model_kind="dynamic", t=t)
        self._last_infer_t = t
        self.inference_count += 1
        d = decide(p, clf, self.cfg, self.is_allowed, self.threshold_offset)
        d.reason = f"{d.reason} ({reason})"
        d.latency_ms = (time.perf_counter() - t0) * 1000
        return self._emit_filter(d, t)


def guard_static(d: Decision, clf, probs: list, xs: list, seq: LandmarkSequence, cfg: EngineConfig) -> Decision:
    """Post-decision safety rules for static signs.

    * out-of-distribution: if the model ships an unknown-sign gate (ood.npz) and the hand shape is
      further from every trained class than the calibrated threshold -> unknown
    * hand count: a sign the model learned as two-handed, seen with one hand only -> unknown
    * stability: if fewer than `min_agreement` of the hold sub-windows agree with the averaged
      result, an "accepted" decision is downgraded to "uncertain" (needs user confirmation)
    """
    if d.status not in ("accepted", "uncertain") or not d.gloss:
        return d
    gate = getattr(clf, "ood", None)
    if gate is not None and xs:
        score = float(np.median(gate.score(np.stack(xs))))
        if score > gate.threshold:
            return Decision("unknown", gloss=None, confidence=d.confidence, margin=d.margin,
                            alternatives=d.alternatives, model_kind=d.model_kind, model_id=d.model_id,
                            reason=f"hand shape unlike any trained sign (distance {score:.1f} > {gate.threshold:.1f})")
    need = getattr(clf, "hands_required", {}).get(d.gloss, 1)
    if need == 2 and len(seq):
        both = float(np.mean(seq.present[:, 0] & seq.present[:, 1]))
        if both < 0.5:
            return Decision("unknown", gloss=None, confidence=d.confidence, margin=d.margin,
                            alternatives=d.alternatives, model_kind=d.model_kind, model_id=d.model_id,
                            reason=f"{d.gloss} is a two-handed sign but only one hand is visible")
    if len(probs) > 1 and d.status == "accepted":
        top = clf.labels.index(d.gloss)
        agree = float(np.mean([int(np.argmax(p)) == top for p in probs]))
        if agree < cfg.min_agreement:
            d.status = "uncertain"
            d.reason = f"prediction unstable during the hold ({agree:.0%} agreement)"
    return d


def predict_once(
    seq: LandmarkSequence,
    kind: str,
    static_clf: GestureClassifier | None,
    dynamic_clf: GestureClassifier | None,
    cfg: EngineConfig,
    is_allowed: Callable[[str], bool],
    dominant_hand: str = "right",
    threshold_offset: float = 0.0,
    camera_aspect: float = 1.0,
) -> Decision:
    """Stateless prediction for a complete, already-segmented landmark sequence."""
    seq.meta.setdefault("aspect", camera_aspect)
    if seq.hand_frame_count() == 0:
        return Decision("no_hands", reason="no hand landmarks in input")
    if kind == "auto":
        e = motion_energy(seq)
        moving = int(np.sum(e >= cfg.moving_speed))
        kind = "dynamic" if (moving >= cfg.min_moving_frames and len(seq) >= cfg.dynamic_min_frames) else "static"
    clf = static_clf if kind == "static" else dynamic_clf
    if clf is None:
        return Decision("model_unavailable", model_kind=kind, reason=f"no deployed {kind} model")
    t0 = time.perf_counter()
    try:
        if kind == "static":
            x = static_features(seq, clf.feature_config, dominant_hand)
        else:
            x = dynamic_features(seq, clf.feature_config, dominant_hand)
    except ValueError as exc:
        return Decision("unknown", model_kind=kind, reason=str(exc))
    p = clf.predict_proba(x)
    d = decide(p, clf, cfg, is_allowed, threshold_offset)
    if kind == "static":
        d = guard_static(d, clf, [p], [x], seq, cfg)
    d.latency_ms = (time.perf_counter() - t0) * 1000
    return d
