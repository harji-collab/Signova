import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  CameraOff,
  Check,
  Eraser,
  Eye,
  FlipHorizontal2,
  Hand,
  Loader2,
  MessageSquarePlus,
  RotateCcw,
  Sparkles,
  Square,
  Undo2,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { LandmarkCanvas } from "../components/LandmarkCanvas";
import {
  AlertBanner,
  Button,
  Panel,
  SectionHeader,
  StatusBadge,
  stateToTone,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError } from "../lib/api";
import { RecognitionSocket, type SocketState } from "../lib/recognitionSocket";
import { enqueueSpeech, speak, stopSpeaking } from "../lib/speech";
import type {
  BufferSnapshot,
  Candidate,
  GlossToTextResponse,
  LanguageCode,
  Prediction,
  ServerMessage,
  TrackingStatus,
} from "../lib/types";
import { useLandmarkStream } from "../lib/useLandmarkStream";

export default function SignToVoice() {
  const {
    userId,
    models,
    vocabulary,
    profile,
    prefs,
    updatePrefs,
    devices,
    refreshDevices,
    recordLatency,
    navigate,
  } = useApp();

  const sock = useRef<RecognitionSocket | null>(null);
  const [sockState, setSockState] = useState<SocketState>("closed");
  const [status, setStatus] = useState<TrackingStatus | null>(null);
  const [buffer, setBuffer] = useState<BufferSnapshot>({
    tokens: [],
    text_preview: "",
    can_undo: false,
  });
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [latestPrediction, setLatestPrediction] = useState<Prediction | null>(null);
  const [log, setLog] = useState<Prediction[]>([]);
  const [notice, setNotice] = useState<{ code: string; message: string } | null>(null);
  const [lang, setLang] = useState<LanguageCode>(profile?.preferred_language ?? "en");
  const [sentence, setSentence] = useState<GlossToTextResponse | null>(null);
  const [editableOutput, setEditableOutput] = useState("");
  const [translating, setTranslating] = useState(false);
  const [manualGloss, setManualGloss] = useState("");
  // Automatic speech: the backend decides what to say (once per recognised sign / spelled word);
  // this page only plays each utterance once, queued, while the toggle is on.
  const [lastSpoken, setLastSpoken] = useState<string[]>([]);
  const spokenIds = useRef<Set<string>>(new Set());
  const speechPrefs = useRef({ on: prefs.autoSpeak, rate: prefs.playbackSpeed, voice: prefs.speechVoiceUri });
  speechPrefs.current = { on: prefs.autoSpeak, rate: prefs.playbackSpeed, voice: prefs.speechVoiceUri };
  const [correctionBanner, setCorrectionBanner] = useState<{
    predicted: string;
    corrected: string;
    consentTraining: boolean;
    consentAdaptation: boolean;
    submitted: boolean;
  } | null>(null);

  useEffect(() => {
    if (profile?.preferred_language) setLang(profile.preferred_language);
  }, [profile?.preferred_language]);

  const usableGlosses = useMemo(
    () => (vocabulary?.entries ?? []).filter((e) => e.usable),
    [vocabulary],
  );

  const onMessage = useCallback(
    (m: ServerMessage) => {
      switch (m.type) {
        case "session":
          setBuffer(m.buffer);
          setCandidates(m.candidates);
          break;
        case "status":
          setStatus(m.status);
          break;
        case "buffer":
          setBuffer(m.buffer);
          setSentence(null);
          break;
        case "candidates":
          setCandidates(m.candidates);
          break;
        case "prediction":
          setLatestPrediction(m.prediction);
          setLog((l) => [m.prediction, ...l].slice(0, 12));
          if (typeof m.prediction.latency_ms === "number") {
            recordLatency(m.prediction.latency_ms, `Live ${m.prediction.model_kind ?? "ONNX"}`);
          }
          if (m.candidate) {
            setCandidates((c) => {
              const filtered = c.filter((x) => x.id !== m.candidate!.id);
              return [...filtered, m.candidate!].slice(-5);
            });
          }
          break;
        case "correction_recorded_locally":
          setCorrectionBanner({
            predicted: m.predicted,
            corrected: m.corrected,
            consentTraining: Boolean(profile?.consent_training_samples),
            consentAdaptation: Boolean(profile?.consent_adaptation_examples),
            submitted: false,
          });
          break;
        case "speak": {
          if (spokenIds.current.has(m.utterance_id)) break;
          spokenIds.current.add(m.utterance_id);
          if (spokenIds.current.size > 200) spokenIds.current = new Set([m.utterance_id]);
          const p = speechPrefs.current;
          if (!p.on) break;
          enqueueSpeech(m.text, m.language, p.rate, p.voice || undefined);
          setLastSpoken((l) => [m.text, ...l].slice(0, 3));
          break;
        }
        case "notice":
        case "error":
          setNotice({ code: m.code, message: m.message });
          break;
      }
    },
    [profile?.consent_adaptation_examples, profile?.consent_training_samples, recordLatency],
  );

  const stream = useLandmarkStream(
    "sign-to-voice",
    (frame) => {
      sock.current?.sendFrame(frame);
    },
    30,
    {
      useFace: true,
      usePose: true,
      deviceId: prefs.cameraId || undefined,
    },
  );

  const stopAll = useCallback(() => {
    stream.stop();
    sock.current?.close();
    sock.current = null;
    setSockState("closed");
  }, [stream]);

  const startAll = useCallback(async () => {
    setNotice(null);
    sock.current?.close();
    const socket = new RecognitionSocket({
      userId,
      params: { speak: "1" },
      onMessage,
      onState: (s, info) => {
        setSockState(s);
        if (s === "superseded") {
          stream.stop();
          setNotice({
            code: "SUPERSEDED",
            message:
              info || "Another tab or window opened a recognition session. Camera stopped.",
          });
        } else if (info && s === "reconnecting") {
          setNotice({ code: "RECONNECTING", message: `WebSocket ${info}` });
        } else if (s === "open") {
          setNotice((prev) => (prev?.code === "RECONNECTING" ? null : prev));
        }
      },
    });
    sock.current = socket;
    socket.connect();
    await stream.start(prefs.cameraId || undefined);
    void refreshDevices();
  }, [userId, onMessage, stream, prefs.cameraId, refreshDevices]);

  // Clean unmount: stop camera, socket, and speech
  useEffect(() => {
    return () => {
      sock.current?.close();
      stopSpeaking();
    };
  }, []);

  const handleCameraChange = async (nextId: string) => {
    updatePrefs({ cameraId: nextId });
    if (stream.running) {
      await stream.start(nextId || undefined);
    }
  };

  const makeSentence = useCallback(async () => {
    if (!buffer.tokens.length) return;
    setTranslating(true);
    setNotice(null);
    try {
      const r = await api.glossToText({
        glosses: buffer.tokens.map((t) => t.gloss),
        target_language: lang,
        use_llm: prefs.useLlmGlossToText,
      });
      setSentence(r);
      setEditableOutput(r.text);
    } catch (e) {
      const err = e as ApiError;
      setNotice({ code: err.code, message: err.message });
    } finally {
      setTranslating(false);
    }
  }, [buffer.tokens, lang, prefs.useLlmGlossToText]);

  const submitCorrectionFeedback = async () => {
    if (!correctionBanner) return;
    try {
      await api.submitFeedback({
        user_id: userId,
        kind: "gesture_label",
        predicted: correctionBanner.predicted,
        corrected: correctionBanner.corrected,
        consent_training: correctionBanner.consentTraining,
        consent_adaptation: correctionBanner.consentAdaptation,
      });
      setCorrectionBanner((b) => (b ? { ...b, submitted: true } : null));
    } catch (e) {
      setNotice({ code: (e as ApiError).code, message: (e as ApiError).message });
    }
  };

  // Keyboard shortcuts for accessibility (when focus is not inside a text input)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        sock.current?.send({ type: "buffer", op: "undo" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const anyModelDeployed =
    models?.static.state === "deployed" || models?.dynamic.state === "deployed";

  const trackingState = status?.state ?? (stream.running ? "no_hands" : "offline");
  const restZoneY =
    typeof profile?.calibration?.rest_zone_y === "number"
      ? profile.calibration.rest_zone_y
      : null;

  // Honest detection readout: NEVER show a confident prediction when backend rejects a gesture
  const renderGestureReadout = () => {
    if (!stream.running) {
      return (
        <div className="rounded-md border border-white/[0.08] bg-[#080B10] p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
              Detection State
            </span>
            <StatusBadge label="standby" tone="neutral" />
          </div>
          <p className="mt-2 font-display text-lg font-medium text-[#8A97A8]">
            Camera stopped
          </p>
          <p className="mt-1 text-xs text-[#8A97A8]">
            Start the camera to extract MediaPipe landmarks locally and stream to the recognition engine.
          </p>
        </div>
      );
    }

    if (trackingState === "no_hands") {
      return (
        <div className="rounded-md border border-white/[0.08] bg-[#080B10] p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
              Waiting for Hands
            </span>
            <StatusBadge label="no_hands" tone="warning" pulse />
          </div>
          <p className="mt-2 font-display text-xl font-semibold text-[#F6C76A]">
            Show your hands in frame
          </p>
          <p className="mt-1 text-xs text-[#8A97A8]">
            No hand landmarks detected. Keep hands centered inside the tracking boundary.
          </p>
        </div>
      );
    }

    if (trackingState === "resting") {
      return (
        <div className="rounded-md border border-[#63E6BE]/30 bg-[#080B10] p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#63E6BE]">
              Rest Zone Active
            </span>
            <StatusBadge label="resting" tone="mint" />
          </div>
          <p className="mt-2 font-display text-xl font-semibold text-[#F4F7FB]">
            Hands at rest
          </p>
          <p className="mt-1 text-xs text-[#8A97A8]">
            Raise hands above the calibrated rest zone to sign.
          </p>
        </div>
      );
    }

    if (latestPrediction?.status === "model_unavailable") {
      return (
        <div className="rounded-md border border-[#F6C76A]/35 bg-[#F6C76A]/10 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#F6C76A]">
              Model Unavailable
            </span>
            <StatusBadge label="untrained" tone="warning" />
          </div>
          <p className="mt-2 text-sm font-medium text-[#F4F7FB]">
            Hand tracking active, but no classifier is deployed.
          </p>
          <p className="mt-1 text-xs text-[#FCE4B3]">{latestPrediction.reason}</p>
        </div>
      );
    }

    if (latestPrediction?.status === "unknown") {
      return (
        <div className="rounded-md border border-[#FF626E]/40 bg-[#FF626E]/10 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#FF626E]">
              Gesture Rejected
            </span>
            <StatusBadge label="unknown" tone="danger" />
          </div>
          <p className="mt-2 font-display text-xl font-semibold text-[#FF626E]">
            Sign not recognized
          </p>
          <p className="mt-1 text-xs text-[#FFD0D4]">
            {latestPrediction.reason || "Confidence or top-2 margin below threshold."}
            {latestPrediction.confidence != null &&
              ` (peak ${(latestPrediction.confidence * 100).toFixed(1)}%)`}
          </p>
        </div>
      );
    }

    if (latestPrediction?.status === "uncertain" || candidates.length > 0) {
      const conf = latestPrediction?.confidence ?? candidates[candidates.length - 1]?.confidence;
      const g = latestPrediction?.gloss ?? candidates[candidates.length - 1]?.gloss;
      return (
        <div className="rounded-md border border-[#F6C76A]/45 bg-[#F6C76A]/10 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#F6C76A]">
              Uncertain — Confirmation Required
            </span>
            <StatusBadge label="uncertain" tone="warning" pulse />
          </div>
          <div className="mt-2 flex items-baseline justify-between gap-2">
            <p className="font-mono text-2xl font-bold text-[#F6C76A]">{g ?? "—"}</p>
            {conf != null && (
              <span className="font-mono text-sm text-[#FCE4B3]">
                {(conf * 100).toFixed(1)}% cal.
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#FCE4B3]">
            Confidence is in the uncertain band (0.55–0.85). Choose a candidate below or dismiss.
          </p>
        </div>
      );
    }

    if (latestPrediction?.status === "accepted" && latestPrediction.gloss) {
      return (
        <div className="rounded-md border border-[#63E6BE]/45 bg-[#63E6BE]/10 p-4">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] uppercase tracking-wider text-[#63E6BE]">
              Accepted Gesture ({latestPrediction.model_kind})
            </span>
            <StatusBadge label="accepted" tone="mint" />
          </div>
          <div className="mt-2 flex items-baseline justify-between gap-2">
            <p className="font-mono text-2xl font-bold text-[#F4F7FB]">
              {latestPrediction.gloss}
            </p>
            {latestPrediction.confidence != null && (
              <span className="font-mono text-sm font-semibold text-[#63E6BE]">
                {(latestPrediction.confidence * 100).toFixed(1)}%
              </span>
            )}
          </div>
          <div className="mt-1.5 flex items-center gap-4 font-mono text-[11px] text-[#8A97A8]">
            {latestPrediction.margin != null && (
              <span>Margin: {(latestPrediction.margin * 100).toFixed(1)}%</span>
            )}
            {latestPrediction.latency_ms != null && (
              <span>Latency: {latestPrediction.latency_ms.toFixed(1)} ms</span>
            )}
          </div>
        </div>
      );
    }

    return (
      <div className="rounded-md border border-[#438CFF]/35 bg-[#080B10] p-4">
        <div className="flex items-center justify-between">
          <span className="font-mono text-[11px] uppercase tracking-wider text-[#438CFF]">
            Tracking Landmarks
          </span>
          <StatusBadge label={trackingState} tone={stateToTone(trackingState)} pulse />
        </div>
        <p className="mt-2 font-display text-lg font-medium text-[#F4F7FB]">
          {trackingState === "holding"
            ? "Hold steady for static sign…"
            : trackingState === "moving"
              ? "Capturing dynamic motion…"
              : "Hands detected — ready to sign"}
        </p>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        code="02 / LIVE RECOGNITION"
        title="Sign to Voice Workspace"
        subtitle="Browser-extracted landmarks stream to local ONNX classifiers. Uncertain predictions require explicit confirmation."
        actions={
          <>
            <StatusBadge
              label={sockState === "open" ? "WS OPEN" : `WS ${sockState}`}
              tone={
                sockState === "open"
                  ? "mint"
                  : sockState === "connecting" || sockState === "reconnecting"
                    ? "warning"
                    : "neutral"
              }
              pulse={sockState === "open"}
            />
            {!anyModelDeployed && (
              <Button variant="secondary" size="sm" onClick={() => navigate("training-studio")}>
                Train a model
              </Button>
            )}
          </>
        }
      />

      {!anyModelDeployed && (
        <AlertBanner
          tone="warning"
          title="No recognition model deployed yet"
          message="Hand tracking and landmark overlays work right now, but signs will not be classified until you record samples and deploy a Static MLP or Dynamic GRU model in Training Studio."
          action={
            <Button size="sm" variant="secondary" onClick={() => navigate("training-studio")}>
              Open Training Studio
            </Button>
          }
        />
      )}

      {stream.error && <AlertBanner tone="danger" title="Camera Error" message={stream.error} />}
      {notice && (
        <AlertBanner
          tone={notice.code === "MODEL_UNTRAINED" ? "warning" : "info"}
          title={notice.code}
          message={notice.message}
        />
      )}

      <div className="grid gap-5 xl:grid-cols-12">
        {/* Left: Large Webcam Preview + Overlay & Camera Controls */}
        <div className="space-y-4 xl:col-span-7">
          <Panel tactical className="overflow-hidden p-3">
            {/* Top Viewport Telemetry Bar */}
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
              <div className="flex items-center gap-2">
                {sockState === "open" ? (
                  <Wifi className="h-3.5 w-3.5 text-[#63E6BE]" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5 text-[#8A97A8]" />
                )}
                <span className="font-mono text-xs text-[#8A97A8]">
                  HANDS:{" "}
                  <strong className="text-[#F4F7FB]">
                    {status?.hands.length ? status.hands.join(" + ").toUpperCase() : "NONE"}
                  </strong>
                </span>
              </div>
              <div className="flex items-center gap-3 font-mono text-[11px] text-[#8A97A8]">
                <span>FPS {status?.fps ?? 0}</span>
                <span>INF {status?.inference_count ?? 0}</span>
                <span>DROP {status?.frames_dropped ?? 0}</span>
              </div>
            </div>

            {/* Viewport Container */}
            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-md border border-white/[0.1] bg-[#080B10] bg-telemetry-grid">
              <video
                ref={stream.videoRef}
                muted
                playsInline
                className={`h-full w-full object-cover ${
                  prefs.mirrorPreview ? "-scale-x-100" : ""
                } ${stream.running ? "opacity-100" : "opacity-0"}`}
              />
              <LandmarkCanvas
                frame={stream.running ? stream.lastFrame : null}
                mirrored={prefs.mirrorPreview}
                showHands={prefs.showHandOverlay}
                showPose={prefs.showPoseOverlay}
                showFace={prefs.showFaceOverlay}
                restZoneY={restZoneY}
                className="absolute inset-0 h-full w-full"
              />

              {/* Subtle Tracking Boundary Guide */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-6 rounded border border-dashed border-white/[0.12]"
              />

              {!stream.running && (
                <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                  <div className="flex h-14 w-14 items-center justify-center rounded-full border border-white/[0.12] bg-[#10151D]">
                    <Camera className="h-6 w-6 text-[#438CFF]" />
                  </div>
                  <p className="mt-3 font-display text-base font-medium text-[#F4F7FB]">
                    Live Recognition Viewport Ready
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-[#8A97A8]">
                    Camera frames stay in browser memory. Only MediaPipe landmark coordinates are
                    sent to your local backend.
                  </p>
                  <Button
                    variant="primary"
                    size="lg"
                    className="mt-4"
                    onClick={() => void startAll()}
                    disabled={stream.loading}
                  >
                    {stream.loading ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" /> Initializing MediaPipe…
                      </>
                    ) : (
                      <>
                        <Camera className="h-4 w-4" /> Start Camera
                      </>
                    )}
                  </Button>
                </div>
              )}
            </div>

            {/* Camera & Overlay Controls */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-3">
              <div className="flex flex-wrap items-center gap-2">
                {stream.running ? (
                  <Button variant="danger" size="sm" onClick={stopAll}>
                    <CameraOff className="h-3.5 w-3.5" />
                    Stop Camera
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={() => void startAll()}
                    disabled={stream.loading}
                  >
                    <Camera className="h-3.5 w-3.5" />
                    {stream.loading ? "Loading…" : "Start Camera"}
                  </Button>
                )}

                <select
                  aria-label="Select camera"
                  value={prefs.cameraId}
                  onChange={(e) => void handleCameraChange(e.target.value)}
                  className="max-w-[200px] rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                >
                  <option value="">Default camera</option>
                  {devices.cameras.map((cam, idx) => (
                    <option key={cam.deviceId || idx} value={cam.deviceId}>
                      {cam.label || `Camera ${idx + 1}`}
                    </option>
                  ))}
                </select>

                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => sock.current?.send({ type: "reset" })}
                  disabled={sockState !== "open"}
                  title="Reset gesture segmentation state"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </Button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => updatePrefs({ mirrorPreview: !prefs.mirrorPreview })}
                  aria-pressed={prefs.mirrorPreview}
                  className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] ${
                    prefs.mirrorPreview
                      ? "border-[#438CFF]/50 bg-[#438CFF]/15 text-[#F4F7FB]"
                      : "border-white/[0.1] bg-[#080B10] text-[#8A97A8]"
                  }`}
                >
                  <FlipHorizontal2 className="h-3 w-3" />
                  Mirror
                </button>
                <button
                  type="button"
                  onClick={() => updatePrefs({ showHandOverlay: !prefs.showHandOverlay })}
                  aria-pressed={prefs.showHandOverlay}
                  className={`inline-flex items-center gap-1 rounded border px-2.5 py-1 font-mono text-[11px] ${
                    prefs.showHandOverlay
                      ? "border-[#63E6BE]/50 bg-[#63E6BE]/15 text-[#63E6BE]"
                      : "border-white/[0.1] bg-[#080B10] text-[#8A97A8]"
                  }`}
                >
                  <Hand className="h-3 w-3" />
                  Hands
                </button>
                <button
                  type="button"
                  onClick={() => updatePrefs({ showPoseOverlay: !prefs.showPoseOverlay })}
                  aria-pressed={prefs.showPoseOverlay}
                  className={`inline-flex items-center gap-1 rounded border px-2.5 py-1 font-mono text-[11px] ${
                    prefs.showPoseOverlay
                      ? "border-[#438CFF]/50 bg-[#438CFF]/15 text-[#F4F7FB]"
                      : "border-white/[0.1] bg-[#080B10] text-[#8A97A8]"
                  }`}
                >
                  <Eye className="h-3 w-3" />
                  Pose
                </button>
                <button
                  type="button"
                  onClick={() => updatePrefs({ showFaceOverlay: !prefs.showFaceOverlay })}
                  aria-pressed={prefs.showFaceOverlay}
                  className={`inline-flex items-center gap-1 rounded border px-2.5 py-1 font-mono text-[11px] ${
                    prefs.showFaceOverlay
                      ? "border-[#F6C76A]/50 bg-[#F6C76A]/15 text-[#F6C76A]"
                      : "border-white/[0.1] bg-[#080B10] text-[#8A97A8]"
                  }`}
                >
                  Face
                </button>
              </div>
            </div>
          </Panel>

          {/* Live Detection Telemetry & Prediction Log */}
          <div className="grid gap-4 md:grid-cols-2">
            {renderGestureReadout()}

            <Panel className="p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
                  Recent Recognition Events
                </span>
                <span className="font-mono text-[10px] text-[#8A97A8]">{log.length} events</span>
              </div>
              {log.length === 0 ? (
                <p className="py-4 text-center text-xs text-[#8A97A8]">
                  No classification events yet in this session.
                </p>
              ) : (
                <ul className="max-h-36 space-y-1.5 overflow-y-auto pr-1 font-mono text-xs">
                  {log.map((p, i) => (
                    <li
                      key={`${p.status}-${p.gloss ?? "none"}-${i}`}
                      className="flex items-center justify-between rounded border border-white/[0.06] bg-[#080B10] px-2.5 py-1.5"
                    >
                      <span className="flex items-center gap-2 truncate">
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            p.status === "accepted"
                              ? "bg-[#63E6BE]"
                              : p.status === "uncertain"
                                ? "bg-[#F6C76A]"
                                : "bg-[#FF626E]"
                          }`}
                        />
                        <span className="font-semibold text-[#F4F7FB]">
                          {p.status === "unknown" ? "REJECTED" : p.gloss ?? p.status}
                        </span>
                      </span>
                      <span className="text-[#8A97A8]">
                        {p.confidence != null ? `${(p.confidence * 100).toFixed(0)}%` : "—"}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>
          </div>
        </div>

        {/* Right: Uncertain Candidate Resolution & Sentence Construction Panel */}
        <div className="space-y-4 xl:col-span-5">
          {/* Pending Uncertain Candidates */}
          {candidates.length > 0 && (
            <Panel className="border-[#F6C76A]/45 bg-[#F6C76A]/[0.06] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-[#F6C76A]">
                  <AlertCircle className="h-4 w-4" />
                  <h2 className="font-display text-sm font-semibold">
                    Confirm Uncertain Sign ({candidates.length})
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-[#FCE4B3]">
                  Human verification required
                </span>
              </div>
              {candidates.map((c) => (
                <div
                  key={c.id}
                  className="rounded-md border border-[#F6C76A]/30 bg-[#080B10] p-3 space-y-2.5"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#8A97A8]">
                      Best guess:{" "}
                      <strong className="font-mono text-[#F4F7FB]">{c.gloss}</strong>
                    </span>
                    <span className="font-mono text-[#F6C76A]">
                      {(c.confidence * 100).toFixed(1)}% · {c.model_kind}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {c.alternatives.map((alt) => (
                      <Button
                        key={alt.gloss}
                        size="sm"
                        variant={alt.gloss === c.gloss ? "primary" : "secondary"}
                        onClick={() =>
                          sock.current?.send({
                            type: "confirm",
                            candidate_id: c.id,
                            gloss: alt.gloss,
                          })
                        }
                      >
                        <Check className="h-3 w-3" />
                        {alt.gloss} ({(alt.probability * 100).toFixed(0)}%)
                      </Button>
                    ))}
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={() =>
                        sock.current?.send({ type: "dismiss", candidate_id: c.id })
                      }
                    >
                      <X className="h-3 w-3" />
                      None of these
                    </Button>
                  </div>
                </div>
              ))}
            </Panel>
          )}

          {/* Optional Feedback Consent Banner on Local Correction */}
          {correctionBanner && (
            <Panel className="border-[#438CFF]/40 bg-[#438CFF]/[0.06] p-4 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-[#7BB1FF]">
                  CORRECTION RECORDED: {correctionBanner.predicted} → {correctionBanner.corrected}
                </span>
                <button
                  type="button"
                  onClick={() => setCorrectionBanner(null)}
                  className="text-[#8A97A8] hover:text-[#F4F7FB]"
                  aria-label="Dismiss correction prompt"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {correctionBanner.submitted ? (
                <p className="text-xs text-[#63E6BE]">
                  Queued for review in Model Intelligence. Nothing retrains automatically.
                </p>
              ) : (
                <>
                  <div className="space-y-1.5 text-xs text-[#8A97A8]">
                    <label className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={correctionBanner.consentTraining}
                        onChange={(e) =>
                          setCorrectionBanner((b) =>
                            b ? { ...b, consentTraining: e.target.checked } : null,
                          )
                        }
                      />
                      Allow approved gesture sample in local training dataset
                    </label>
                    <label className="flex items-center gap-2">
                      <input
                        type="checkbox"
                        checked={correctionBanner.consentAdaptation}
                        onChange={(e) =>
                          setCorrectionBanner((b) =>
                            b ? { ...b, consentAdaptation: e.target.checked } : null,
                          )
                        }
                      />
                      Allow correction in language adaptation examples
                    </label>
                  </div>
                  <Button size="sm" variant="primary" onClick={() => void submitCorrectionFeedback()}>
                    <MessageSquarePlus className="h-3.5 w-3.5" />
                    Send to Feedback Queue
                  </Button>
                </>
              )}
            </Panel>
          )}

          {/* Sentence Construction Panel */}
          <Panel className="p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
              <div>
                <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                  Sentence Construction
                </h2>
                <p className="text-xs text-[#8A97A8]">
                  Confirmed gloss tokens remain the source of truth.
                </p>
              </div>
              <span className="font-mono text-xs text-[#8A97A8]">
                {buffer.tokens.length} token{buffer.tokens.length === 1 ? "" : "s"}
              </span>
            </div>

            {/* Raw Gloss Tokens Buffer (aria-live for accessibility) */}
            <div
              aria-live="polite"
              aria-label="Confirmed sign gloss tokens"
              className="min-h-[88px] rounded-md border border-white/[0.1] bg-[#080B10] p-3"
            >
              <p className="mb-2 font-mono text-[10px] uppercase tracking-wider text-[#8A97A8]">
                Raw Gloss Sequence
              </p>
              {buffer.tokens.length === 0 ? (
                <p className="text-xs text-[#8A97A8]">
                  Accepted or manually added gloss tokens appear here…
                </p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {buffer.tokens.map((t) => (
                    <span
                      key={t.id}
                      className="inline-flex items-center gap-1.5 rounded border border-[#438CFF]/40 bg-[#171E29] px-2.5 py-1 font-mono text-xs font-medium text-[#F4F7FB]"
                    >
                      <span>{t.gloss}</span>
                      <span className="text-[10px] text-[#8A97A8]">({t.source})</span>
                      <button
                        type="button"
                        onClick={() =>
                          sock.current?.send({ type: "buffer", op: "delete", token_id: t.id })
                        }
                        aria-label={`Remove ${t.gloss}`}
                        className="ml-0.5 rounded p-0.5 text-[#8A97A8] hover:bg-[#FF626E]/20 hover:text-[#FF626E]"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Optional Validated Gloss Append (useful when socket is open) */}
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Append validated gloss"
                value={manualGloss}
                onChange={(e) => setManualGloss(e.target.value)}
                disabled={sockState !== "open" || usableGlosses.length === 0}
                className="flex-1 min-w-[160px] rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB] disabled:opacity-50"
              >
                <option value="">
                  {usableGlosses.length
                    ? "Append validated gloss…"
                    : "No validated glosses yet"}
                </option>
                {usableGlosses.map((e) => (
                  <option key={e.gloss} value={e.gloss}>
                    {e.gloss} — {e.english}
                  </option>
                ))}
              </select>
              <Button
                size="sm"
                variant="secondary"
                disabled={!manualGloss || sockState !== "open"}
                onClick={() => {
                  if (!manualGloss) return;
                  sock.current?.send({ type: "buffer", op: "append", gloss: manualGloss });
                  setManualGloss("");
                }}
              >
                Add Token
              </Button>
            </div>

            {/* Buffer & Translation Controls */}
            <div className="flex flex-wrap items-center gap-2 border-t border-white/[0.08] pt-3">
              <Button
                size="sm"
                variant="secondary"
                disabled={!buffer.can_undo || sockState !== "open"}
                onClick={() => sock.current?.send({ type: "buffer", op: "undo" })}
                title="Undo last token (Ctrl+Z)"
              >
                <Undo2 className="h-3.5 w-3.5" />
                Undo
              </Button>
              <Button
                size="sm"
                variant="secondary"
                disabled={!buffer.tokens.length || sockState !== "open"}
                onClick={() => sock.current?.send({ type: "buffer", op: "clear" })}
              >
                <Eraser className="h-3.5 w-3.5" />
                Clear
              </Button>
              <Button
                size="sm"
                variant="secondary"
                disabled={!buffer.tokens.length || sockState !== "open"}
                onClick={() => sock.current?.send({ type: "buffer", op: "space" })}
                title="End the fingerspelled word (it is spoken if automatic speech is on)"
              >
                Space
              </Button>

              <select
                aria-label="Output language"
                value={lang}
                onChange={(e) => setLang(e.target.value as LanguageCode)}
                className="rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
              >
                <option value="en">English (en)</option>
                <option value="ta">Tamil (ta)</option>
              </select>

              <label className="inline-flex items-center gap-1.5 text-xs text-[#8A97A8]">
                <input
                  type="checkbox"
                  checked={prefs.useLlmGlossToText}
                  onChange={(e) => updatePrefs({ useLlmGlossToText: e.target.checked })}
                />
                Ollama sentence
              </label>

              <label
                className="inline-flex items-center gap-1.5 text-xs text-[#8A97A8]"
                title="Speaks each recognised sign once (offline browser voice). Fingerspelled words are spoken when you lower your hands or press Space."
              >
                <input
                  type="checkbox"
                  checked={prefs.autoSpeak}
                  onChange={(e) => {
                    updatePrefs({ autoSpeak: e.target.checked });
                    if (!e.target.checked) stopSpeaking();
                  }}
                />
                Speak automatically
              </label>

              <Button
                size="sm"
                variant="mint"
                className="ml-auto"
                disabled={!buffer.tokens.length || translating}
                onClick={() => void makeSentence()}
              >
                {translating ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                Confirm &amp; Translate
              </Button>
            </div>

            {prefs.autoSpeak && lastSpoken.length > 0 && (
              <p className="font-mono text-[11px] text-[#8A97A8]" aria-live="polite">
                Spoken: <span className="text-[#63E6BE]">{lastSpoken[0]}</span>
                {lastSpoken.length > 1 && <span> · before: {lastSpoken.slice(1).join(" · ")}</span>}
              </p>
            )}

            {/* Interpreted & Editable Output */}
            {sentence && (
              <div className="space-y-3 rounded-md border border-white/[0.12] bg-[#080B10] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] uppercase tracking-wider text-[#63E6BE]">
                    {sentence.is_inferred
                      ? `AI Suggestion (${sentence.llm_model ?? "Ollama"})`
                      : "Literal Rendering (Rule-Based)"}
                  </span>
                  <span className="font-mono text-[11px] text-[#8A97A8]">
                    {sentence.latency_ms.toFixed(0)} ms
                  </span>
                </div>

                {/* High-contrast live caption + editable field */}
                <label className="block space-y-1">
                  <span className="text-xs text-[#8A97A8]">Editable Output ({lang.toUpperCase()})</span>
                  <textarea
                    rows={2}
                    value={editableOutput}
                    onChange={(e) => setEditableOutput(e.target.value)}
                    className="w-full rounded-md border border-white/[0.15] bg-[#10151D] p-3 text-lg font-medium leading-snug text-[#F4F7FB]"
                  />
                </label>

                {/* Confirmed literal fallback always visible */}
                <div className="rounded border border-white/[0.06] bg-[#10151D] px-3 py-2 text-xs">
                  <span className="font-mono text-[#8A97A8]">LITERAL: </span>
                  <span className="text-[#F4F7FB]">{sentence.literal_text}</span>
                </div>

                {sentence.warnings.map((w) => (
                  <p key={w} className="text-xs text-[#F6C76A]">
                    {w}
                  </p>
                ))}

                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={!editableOutput.trim()}
                    onClick={() =>
                      speak(editableOutput, lang, prefs.playbackSpeed, prefs.speechVoiceUri)
                    }
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                    Speak Output
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() =>
                      speak(sentence.literal_text, lang, prefs.playbackSpeed, prefs.speechVoiceUri)
                    }
                  >
                    Speak Literal
                  </Button>
                  <Button size="sm" variant="ghost" onClick={stopSpeaking}>
                    <VolumeX className="h-3.5 w-3.5" />
                    Stop
                  </Button>
                </div>
              </div>
            )}

            {/* Quick Speak raw text preview even before LLM */}
            {!sentence && buffer.text_preview && (
              <div className="flex items-center justify-between rounded border border-white/[0.08] bg-[#080B10] px-3 py-2 text-xs">
                <span className="text-[#8A97A8]">
                  Preview: <strong className="text-[#F4F7FB]">{buffer.text_preview}</strong>
                </span>
                <button
                  type="button"
                  onClick={() =>
                    speak(buffer.text_preview, lang, prefs.playbackSpeed, prefs.speechVoiceUri)
                  }
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-[#438CFF] hover:underline"
                >
                  <Square className="h-3 w-3" /> Speak preview
                </button>
              </div>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
