import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Database,
  Eye,
  FlipHorizontal2,
  Layers,
  Loader2,
  Pause,
  Play,
  Plus,
  Rocket,
  Square,
  Trash2,
  Video,
} from "lucide-react";
import { EvaluationReport } from "../components/EvaluationReport";
import { ImageDatasetImport } from "../components/ImageDatasetImport";
import { LandmarkCanvas } from "../components/LandmarkCanvas";
import {
  AlertBanner,
  Button,
  EmptyState,
  LoadingPanel,
  Modal,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError } from "../lib/api";
import type {
  DatasetStatistics,
  DatasetVersion,
  EpochRecord,
  ImageDataset,
  KindReadiness,
  LandmarkFrame,
  ModelKind,
  ModelsResponse,
  Sample,
  SampleDetailResponse,
  TrainingStatusResponse,
} from "../lib/types";
import { useLandmarkStream } from "../lib/useLandmarkStream";

const NONE_LABEL = "_NONE";

function TrainingCurveChart({ history }: { history: EpochRecord[] }) {
  if (history.length < 2) {
    return (
      <div className="flex h-40 items-center justify-center rounded border border-white/[0.08] bg-[#080B10] font-mono text-xs text-[#8A97A8]">
        Waiting for epoch metrics (≥ 2 epochs)…
      </div>
    );
  }

  const w = 520;
  const h = 160;
  const pad = 24;
  const maxLoss = Math.max(
    0.5,
    ...history.map((r) => Math.max(r.train_loss, r.val_loss ?? 0)),
  );

  const toX = (i: number) =>
    pad + (i / Math.max(1, history.length - 1)) * (w - pad * 2);
  const toLossY = (v: number) =>
    h - pad - Math.min(1, v / maxLoss) * (h - pad * 2);
  const toAccY = (v: number) =>
    h - pad - Math.max(0, Math.min(1, v)) * (h - pad * 2);

  const line = (pts: [number, number][]) =>
    pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

  const trainLossPath = line(history.map((r, i) => [toX(i), toLossY(r.train_loss)]));
  const valLossPts = history
    .map((r, i) => (r.val_loss != null ? ([toX(i), toLossY(r.val_loss)] as [number, number]) : null))
    .filter((x): x is [number, number] => x !== null);
  const valAccPts = history
    .map((r, i) =>
      r.val_accuracy != null ? ([toX(i), toAccY(r.val_accuracy)] as [number, number]) : null,
    )
    .filter((x): x is [number, number] => x !== null);

  return (
    <div className="space-y-2 rounded-md border border-white/[0.08] bg-[#080B10] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
        <span className="text-[#8A97A8]">LIVE TRAINING CURVES ({history.length} epochs)</span>
        <div className="flex items-center gap-3">
          <span className="text-[#438CFF]">— Train loss</span>
          <span className="text-[#F6C76A]">— Val loss</span>
          <span className="text-[#63E6BE]">— Val acc</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-40 w-full">
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="rgba(255,255,255,0.12)" />
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="rgba(255,255,255,0.12)" />
        <path d={trainLossPath} fill="none" stroke="#438CFF" strokeWidth="2" />
        {valLossPts.length > 1 && (
          <path d={line(valLossPts)} fill="none" stroke="#F6C76A" strokeWidth="1.75" strokeDasharray="4 3" />
        )}
        {valAccPts.length > 1 && (
          <path d={line(valAccPts)} fill="none" stroke="#63E6BE" strokeWidth="2" />
        )}
      </svg>
    </div>
  );
}

export default function TrainingStudio() {
  const { vocabulary, prefs, updatePrefs, devices, navigate, refreshCore } = useApp();

  const [stats, setStats] = useState<DatasetStatistics | null>(null);
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [training, setTraining] = useState<TrainingStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);

  const [label, setLabel] = useState("");
  const [kind, setKind] = useState<ModelKind>("static");
  const [signer, setSigner] = useState("s01");
  const [phase, setPhase] = useState<"idle" | "countdown" | "recording">("idle");
  const [countdownSec, setCountdownSec] = useState(0);
  const [recProgress, setRecProgress] = useState(0);
  const [statusMsg, setStatusMsg] = useState<{ tone: "info" | "mint" | "danger" | "warning"; text: string } | null>(null);

  // Training config
  const [trainSource, setTrainSource] = useState<"samples" | "images">("samples");
  const [imageDatasets, setImageDatasets] = useState<ImageDataset[]>([]);
  const [imageDatasetId, setImageDatasetId] = useState("");
  const [patience, setPatience] = useState(15);
  const [trainKind, setTrainKind] = useState<ModelKind>("static");
  const [datasetVersion, setDatasetVersion] = useState("new");
  const [epochs, setEpochs] = useState(60);
  const [learningRate, setLearningRate] = useState(0.001);
  const [batchSize, setBatchSize] = useState(64);
  const [minSamples, setMinSamples] = useState(10);
  const [augment, setAugment] = useState(true);
  const [augmentCopies, setAugmentCopies] = useState(4);
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda">("auto");
  const [seed, setSeed] = useState(42);
  const [versionNote, setVersionNote] = useState("");

  // Sample Review Modal
  const [reviewSample, setReviewSample] = useState<SampleDetailResponse | null>(null);
  const [reviewIdx, setReviewIdx] = useState(0);
  const [reviewPlaying, setReviewPlaying] = useState(true);

  const framesRef = useRef<LandmarkFrame[]>([]);
  const recordingRef = useRef(false);
  const unmountedRef = useRef(false);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      recordingRef.current = false;
    };
  }, []);

  const refresh = useCallback(async () => {
    try {
      const [s, v, m, t, smp, imgs] = await Promise.all([
        api.datasetStatistics(minSamples),
        api.datasetVersions(),
        api.models(),
        api.trainingStatus(),
        api.listSamples({ label: label || undefined, limit: 60 }),
        api.imageDatasets(minSamples).catch(() => [] as ImageDataset[]),
      ]);
      if (unmountedRef.current) return;
      setImageDatasets(imgs);
      setImageDatasetId((cur) =>
        cur && imgs.some((d) => d.id === cur) ? cur : (imgs.find((d) => d.status === "succeeded")?.id ?? ""),
      );
      setStats(s);
      setVersions(v);
      setModels(m);
      setTraining(t);
      setSamples(smp.samples);
    } catch (e) {
      setStatusMsg({ tone: "danger", text: (e as ApiError).message });
    } finally {
      if (!unmountedRef.current) setLoading(false);
    }
  }, [label, minSamples]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!training?.active) return;
    const id = window.setInterval(() => {
      void refresh();
    }, 1500);
    return () => window.clearInterval(id);
  }, [training?.active, refresh]);

  // Skeleton playback loop in modal
  useEffect(() => {
    if (!reviewSample || !reviewPlaying || reviewSample.frames.length === 0) return;
    const id = window.setInterval(() => {
      setReviewIdx((i) => (i + 1) % reviewSample.frames.length);
    }, 50);
    return () => window.clearInterval(id);
  }, [reviewSample, reviewPlaying]);

  const stream = useLandmarkStream(
    "training-studio",
    (frame) => {
      if (recordingRef.current && framesRef.current.length < 300) {
        framesRef.current.push(frame);
      }
    },
    30,
    {
      useFace: true,
      usePose: true,
      deviceId: prefs.cameraId || undefined,
    },
  );

  const usable = useMemo(
    () => (vocabulary?.entries ?? []).filter((e) => e.usable),
    [vocabulary],
  );

  const recordSample = async () => {
    if (!label) {
      setStatusMsg({ tone: "warning", text: "Select a validated sign or _NONE before recording." });
      return;
    }
    if (!/^[A-Za-z0-9_.-]+$/.test(signer.trim())) {
      setStatusMsg({ tone: "warning", text: "Signer ID must match letters, numbers, _, ., or -." });
      return;
    }
    setStatusMsg(null);
    setPhase("countdown");
    for (let s = 3; s >= 1; s--) {
      if (unmountedRef.current) return;
      setCountdownSec(s);
      await new Promise((r) => setTimeout(r, 1000));
    }
    if (unmountedRef.current) return;

    framesRef.current = [];
    recordingRef.current = true;
    setPhase("recording");
    setRecProgress(0);

    const durationMs = kind === "static" ? 1000 : 2500;
    const startT = Date.now();
    while (Date.now() - startT < durationMs) {
      if (unmountedRef.current) return;
      setRecProgress(Math.min(100, ((Date.now() - startT) / durationMs) * 100));
      await new Promise((r) => setTimeout(r, 50));
    }

    recordingRef.current = false;
    setPhase("idle");
    setRecProgress(0);

    const captured = framesRef.current;
    const withHands = captured.filter((f) => f.left_hand || f.right_hand).length;
    try {
      const created = await api.createSample({
        label,
        kind,
        signer_id: signer.trim(),
        frames: captured,
        dominant_hand: "right",
      });
      setStatusMsg({
        tone: "mint",
        text: `Saved sample ${created.id.slice(0, 8)}: ${created.n_frames} frames (${withHands} with hands).`,
      });
      await refresh();
      void refreshCore();
    } catch (e) {
      setStatusMsg({
        tone: "danger",
        text: `Sample rejected: ${(e as ApiError).message}`,
      });
    }
  };

  const openSampleReview = async (id: string) => {
    try {
      const detail = await api.getSample(id);
      setReviewSample(detail);
      setReviewIdx(0);
      setReviewPlaying(true);
    } catch (e) {
      setStatusMsg({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const startTrainingJob = async () => {
    setStatusMsg(null);
    try {
      const job = await api.startTraining({
        kind: effectiveKind,
        source: trainSource,
        image_dataset: trainSource === "images" ? imageDatasetId : undefined,
        dataset_version: datasetVersion,
        epochs,
        patience,
        learning_rate: learningRate,
        batch_size: batchSize,
        min_samples_per_class: minSamples,
        augment,
        augment_copies: augment ? augmentCopies : 0,
        device,
        seed,
      });
      setStatusMsg({
        tone: "info",
        text: `Started ${effectiveKind} training job ${job.id} (${job.dataset_version}).`,
      });
      await refresh();
    } catch (e) {
      setStatusMsg({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const handleDeploy = async (modelId: string) => {
    try {
      await api.deployModel(modelId, "Deployed from Training Studio");
      setStatusMsg({ tone: "mint", text: `Model ${modelId} deployed.` });
      await refresh();
      void refreshCore();
    } catch (e) {
      setStatusMsg({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const effectiveKind: ModelKind = trainSource === "images" ? "static" : trainKind;
  const selectedImageDataset = imageDatasets.find((d) => d.id === imageDatasetId) ?? null;
  const readiness: KindReadiness | undefined =
    trainSource === "images"
      ? (selectedImageDataset?.readiness ?? {
          ready: false,
          trainable_labels: [],
          reasons: ["Import an image dataset below and select it for training."],
        })
      : stats?.readiness[trainKind];

  const chooseSource = (src: "samples" | "images") => {
    setTrainSource(src);
    // recommended settings for each data source (editable)
    if (src === "images") {
      setEpochs(100);
      setBatchSize(128);
      setPatience(10);
      setAugmentCopies(2);
    } else {
      setEpochs(60);
      setBatchSize(64);
      setPatience(15);
      setAugmentCopies(4);
    }
  };

  const activeJob = training?.active ?? null;
  const latestFinishedJob = training?.recent.find((j) => j.status !== "running" && j.status !== "queued");
  const chartJob = activeJob ?? latestFinishedJob ?? null;

  if (loading && !stats) {
    return <LoadingPanel label="Loading dataset statistics & training studio…" />;
  }

  return (
    <div className="space-y-6">
      <SectionHeader
        code="04 / DATASET & MODEL TRAINING"
        title="Training Studio"
        subtitle="Record validated landmark samples or import a sign image dataset, freeze immutable dataset versions, and train local Static MLP or Dynamic GRU ONNX classifiers."
        actions={
          <Button variant="secondary" size="sm" onClick={() => navigate("sign-dictionary")}>
            Manage &amp; Validate Vocabulary
          </Button>
        }
      />

      {vocabulary && usable.length === 0 && (
        <AlertBanner
          tone="warning"
          title="No validated signs available for recording"
          message="Strict vocabulary mode is active. Validate at least two signs in the Sign Dictionary (with reviewer name and reference) before collecting sign samples."
          action={
            <Button size="sm" variant="secondary" onClick={() => navigate("sign-dictionary")}>
              Go to Sign Dictionary
            </Button>
          }
        />
      )}

      {stream.error && <AlertBanner tone="danger" title="Camera Error" message={stream.error} />}
      {statusMsg && <AlertBanner tone={statusMsg.tone} message={statusMsg.text} />}

      {/* Top Grid: Capture Viewport & Sample Collector */}
      <div className="grid gap-5 xl:grid-cols-12">
        {/* Camera + Capture */}
        <Panel tactical className="p-4 space-y-4 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Video className="h-4 w-4 text-[#438CFF]" />
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Landmark Capture Booth
              </h2>
            </div>
            <div className="flex items-center gap-2 font-mono text-xs">
              <span className="text-[#8A97A8]">HANDS SEEN:</span>
              <span
                className={
                  stream.lastFrame?.left_hand || stream.lastFrame?.right_hand
                    ? "text-[#63E6BE]"
                    : "text-[#8A97A8]"
                }
              >
                {[
                  stream.lastFrame?.left_hand && "LEFT",
                  stream.lastFrame?.right_hand && "RIGHT",
                ]
                  .filter(Boolean)
                  .join(" + ") || "NONE"}
              </span>
            </div>
          </div>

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
              showHands
              showPose
              showFace={false}
              className="absolute inset-0 h-full w-full"
            />

            {/* Countdown / Recording Overlay */}
            {phase === "countdown" && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/55">
                <p className="font-mono text-xs uppercase tracking-widest text-[#F6C76A]">
                  Prepare Sign: {label}
                </p>
                <p className="mt-2 font-display text-6xl font-bold text-[#F4F7FB]">
                  {countdownSec}
                </p>
              </div>
            )}

            {phase === "recording" && (
              <div className="absolute inset-x-4 bottom-4 rounded-md border border-[#FF626E]/60 bg-[#080B10]/90 p-3">
                <div className="mb-1.5 flex items-center justify-between font-mono text-xs">
                  <span className="flex items-center gap-1.5 text-[#FF626E]">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#FF626E]" />
                    RECORDING {kind.toUpperCase()} ({label})
                  </span>
                  <span className="text-[#F4F7FB]">{Math.round(recProgress)}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full bg-[#FF626E] transition-all duration-75"
                    style={{ width: `${recProgress}%` }}
                  />
                </div>
              </div>
            )}

            {!stream.running && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <Camera className="h-8 w-8 text-[#438CFF]" />
                <p className="mt-2 text-sm font-medium text-[#F4F7FB]">
                  Start camera to record landmark sequences
                </p>
                <p className="mt-1 text-xs text-[#8A97A8]">
                  Verify handedness: raise only your RIGHT hand and confirm the indicator reads RIGHT.
                </p>
                <Button
                  variant="primary"
                  size="sm"
                  className="mt-4"
                  onClick={() => void stream.start(prefs.cameraId || undefined)}
                  disabled={stream.loading}
                >
                  {stream.loading ? "Initializing…" : "Start Camera"}
                </Button>
              </div>
            )}
          </div>

          {/* Camera & Capture Controls */}
          <div className="grid gap-3 border-t border-white/[0.08] pt-3 sm:grid-cols-2 lg:grid-cols-4">
            <select
              aria-label="Select sign label"
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              className="rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
            >
              <option value="">Select sign…</option>
              {usable.map((e) => (
                <option key={e.gloss} value={e.gloss}>
                  {e.gloss} ({e.sample_count})
                </option>
              ))}
              <option value={NONE_LABEL}>{NONE_LABEL} (rest / non-sign)</option>
            </select>

            <select
              aria-label="Gesture capture mode"
              value={kind}
              onChange={(e) => setKind(e.target.value as ModelKind)}
              className="rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
            >
              <option value="static">Static (1.0 s hold)</option>
              <option value="dynamic">Dynamic (2.5 s motion)</option>
            </select>

            <input
              aria-label="Signer ID"
              value={signer}
              onChange={(e) => setSigner(e.target.value)}
              placeholder="Signer ID (e.g. s01)"
              className="rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
            />

            <Button
              variant="mint"
              disabled={!stream.running || phase !== "idle"}
              onClick={() => void recordSample()}
            >
              {phase === "countdown"
                ? `Ready ${countdownSec}…`
                : phase === "recording"
                  ? "Recording…"
                  : "Record Sample"}
            </Button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#8A97A8]">
            <div className="flex items-center gap-2">
              {stream.running ? (
                <Button size="sm" variant="danger" onClick={stream.stop}>
                  <CameraOff className="h-3.5 w-3.5" /> Stop Camera
                </Button>
              ) : (
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => void stream.start(prefs.cameraId || undefined)}
                >
                  <Camera className="h-3.5 w-3.5" /> Start Camera
                </Button>
              )}
              <select
                aria-label="Camera device"
                value={prefs.cameraId}
                onChange={(e) => {
                  updatePrefs({ cameraId: e.target.value });
                  if (stream.running) void stream.start(e.target.value || undefined);
                }}
                className="max-w-[170px] rounded border border-white/[0.12] bg-[#080B10] px-2 py-1 text-xs text-[#F4F7FB]"
              >
                <option value="">Default camera</option>
                {devices.cameras.map((c, i) => (
                  <option key={c.deviceId || i} value={c.deviceId}>
                    {c.label || `Camera ${i + 1}`}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => updatePrefs({ mirrorPreview: !prefs.mirrorPreview })}
                className="inline-flex items-center gap-1 rounded border border-white/[0.1] bg-[#080B10] px-2 py-1 font-mono text-[11px] text-[#F4F7FB]"
              >
                <FlipHorizontal2 className="h-3 w-3" />
                {prefs.mirrorPreview ? "Mirrored" : "Raw"}
              </button>
            </div>
            <span className="font-mono text-[11px]">
              Tip: Raise RIGHT hand alone to verify handedness.
            </span>
          </div>
        </Panel>

        {/* Dataset Quality, Class Distribution & Sample Review */}
        <div className="space-y-4 xl:col-span-5">
          <Panel className="p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
              <div>
                <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                  Dataset Health &amp; Distribution
                </h2>
                <p className="text-xs text-[#8A97A8]">
                  {stats?.total_samples ?? 0} total samples · {stats?.signers.length ?? 0} signer(s)
                </p>
              </div>
              {stats?.imbalance_ratio != null && (
                <span className="font-mono text-xs text-[#8A97A8]">
                  Imbalance {stats.imbalance_ratio.toFixed(1)}×
                </span>
              )}
            </div>

            {stats?.warnings.map((w) => (
              <div
                key={w}
                className="flex items-start gap-2 rounded border border-[#F6C76A]/35 bg-[#F6C76A]/10 p-2.5 text-xs text-[#FCE4B3]"
              >
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{w}</span>
              </div>
            ))}

            {!stats || stats.total_samples === 0 ? (
              <EmptyState
                icon={Database}
                title="No Dataset Recorded Yet"
                description="Select a validated sign on the left, enter a signer ID (e.g. s01), and record at least 10 samples per sign across ≥ 3 signers."
              />
            ) : (
              <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
                {Object.entries(stats.labels).map(([gloss, row]) => {
                  const pct = Math.min(100, (row.total / Math.max(minSamples, 1)) * 100);
                  return (
                    <div
                      key={gloss}
                      className="rounded border border-white/[0.08] bg-[#080B10] p-2.5 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-[#F4F7FB]">{gloss}</span>
                        <span className="font-mono text-[11px] text-[#8A97A8]">
                          S:{row.static} · D:{row.dynamic} · {row.signers.length} signer(s)
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
                        <div
                          className={`h-full ${
                            row.total >= minSamples ? "bg-[#63E6BE]" : "bg-[#438CFF]"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Dataset Versions */}
            <div className="border-t border-white/[0.08] pt-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
                  Frozen Dataset Versions ({versions.length})
                </span>
              </div>
              <div className="flex gap-2">
                <input
                  value={versionNote}
                  onChange={(e) => setVersionNote(e.target.value)}
                  placeholder="Snapshot note (optional)"
                  className="flex-1 rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                />
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!stats || stats.total_samples === 0}
                  onClick={async () => {
                    try {
                      const dv = await api.createDatasetVersion(versionNote);
                      setVersionNote("");
                      setStatusMsg({
                        tone: "mint",
                        text: `Created immutable dataset version ${dv.version} (${dv.n_samples} samples).`,
                      });
                      await refresh();
                    } catch (e) {
                      setStatusMsg({ tone: "danger", text: (e as ApiError).message });
                    }
                  }}
                >
                  <Plus className="h-3.5 w-3.5" /> Freeze
                </Button>
              </div>
            </div>
          </Panel>

          {/* Recorded Sample Review Queue */}
          <Panel className="p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-sm font-semibold text-[#F4F7FB]">
                Recorded Samples {label ? `(${label})` : "(Recent)"}
              </h3>
              <span className="font-mono text-xs text-[#8A97A8]">{samples.length} shown</span>
            </div>
            {samples.length === 0 ? (
              <p className="py-4 text-center text-xs text-[#8A97A8]">
                No recorded samples match the current filter.
              </p>
            ) : (
              <ul className="max-h-52 space-y-1.5 overflow-y-auto pr-1 text-xs">
                {samples.map((s) => {
                  const handPct = s.n_frames ? Math.round((s.hand_frames / s.n_frames) * 100) : 0;
                  return (
                    <li
                      key={s.id}
                      className="flex items-center justify-between gap-2 rounded border border-white/[0.08] bg-[#080B10] px-3 py-2"
                    >
                      <div className="min-w-0">
                        <p className="truncate font-mono font-medium text-[#F4F7FB]">
                          {s.label} · {s.kind} · {s.signer_id}
                        </p>
                        <p className="font-mono text-[10px] text-[#8A97A8]">
                          {s.n_frames}f · {handPct}% hands · {s.duration_ms}ms
                        </p>
                      </div>
                      <div className="flex items-center gap-1">
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => void openSampleReview(s.id)}
                          aria-label={`Review sample ${s.id}`}
                        >
                          <Eye className="h-3.5 w-3.5" />
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={async () => {
                            await api.deleteSample(s.id);
                            await refresh();
                          }}
                          aria-label={`Delete sample ${s.id}`}
                        >
                          <Trash2 className="h-3.5 w-3.5 text-[#FF626E]" />
                        </Button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </Panel>
        </div>
      </div>

      {/* Bulk image dataset import (MediaPipe landmarks from a folder-per-sign image dataset) */}
      <ImageDatasetImport
        datasets={imageDatasets}
        selectedId={trainSource === "images" ? imageDatasetId : ""}
        onUseForTraining={(id) => {
          setImageDatasetId(id);
          if (trainSource !== "images") chooseSource("images");
        }}
        onChanged={refresh}
      />

      {/* Bottom Section: Training Configuration + Live Progress & Curves */}
      <div className="grid gap-5 xl:grid-cols-12">
        {/* Training Parameters */}
        <Panel className="p-5 space-y-4 xl:col-span-5">
          <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[#438CFF]" />
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Training Configuration
              </h2>
            </div>
            <StatusBadge
              label={readiness?.ready ? "ready" : "not ready"}
              tone={readiness?.ready ? "mint" : "warning"}
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1 text-xs sm:col-span-2">
              <span className="text-[#8A97A8]">Training Data</span>
              <select
                value={trainSource}
                onChange={(e) => chooseSource(e.target.value as "samples" | "images")}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
              >
                <option value="samples">Recorded landmark samples (webcam)</option>
                <option value="images">Imported image dataset (static signs)</option>
              </select>
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Model Architecture</span>
              <select
                value={effectiveKind}
                onChange={(e) => setTrainKind(e.target.value as ModelKind)}
                disabled={trainSource === "images"}
                title={trainSource === "images" ? "Still images train the static handshape MLP only" : undefined}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB] disabled:opacity-60"
              >
                <option value="static">Static MLP (handshape)</option>
                <option value="dynamic">Dynamic GRU (sequence)</option>
              </select>
            </label>

            {trainSource === "images" ? (
              <label className="space-y-1 text-xs">
                <span className="text-[#8A97A8]">Image Dataset</span>
                <select
                  value={imageDatasetId}
                  onChange={(e) => setImageDatasetId(e.target.value)}
                  className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
                >
                  {!imageDatasets.some((d) => d.status === "succeeded") && <option value="">none imported</option>}
                  {imageDatasets
                    .filter((d) => d.status === "succeeded")
                    .map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name} ({d.totals.usable_for_training ?? 0} usable)
                      </option>
                    ))}
                </select>
              </label>
            ) : (
              <label className="space-y-1 text-xs">
                <span className="text-[#8A97A8]">Dataset Version</span>
                <select
                  value={datasetVersion}
                  onChange={(e) => setDatasetVersion(e.target.value)}
                  className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
                >
                  <option value="new">new (freeze current)</option>
                  <option value="latest">latest</option>
                  {versions.map((v) => (
                    <option key={v.version} value={v.version}>
                      {v.version} ({v.n_samples} samples)
                    </option>
                  ))}
                </select>
              </label>
            )}

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Epochs (1–500)</span>
              <input
                type="number"
                min={1}
                max={500}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Learning Rate</span>
              <input
                type="number"
                step="0.0001"
                min={0.00001}
                max={1}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Batch Size (4–1024)</span>
              <input
                type="number"
                min={4}
                max={1024}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Min Samples / Class</span>
              <input
                type="number"
                min={2}
                max={1000}
                value={minSamples}
                onChange={(e) => setMinSamples(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Device</span>
              <select
                value={device}
                onChange={(e) => setDevice(e.target.value as "auto" | "cpu" | "cuda")}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              >
                <option value="auto">auto</option>
                <option value="cpu">cpu</option>
                <option value="cuda">cuda</option>
              </select>
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Random Seed</span>
              <input
                type="number"
                min={0}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Early-Stop Patience (epochs)</span>
              <input
                type="number"
                min={1}
                max={200}
                value={patience}
                onChange={(e) => setPatience(Number(e.target.value))}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 font-mono text-xs text-[#F4F7FB]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-white/[0.08] bg-[#080B10] px-3 py-2 text-xs">
            <label className="inline-flex items-center gap-2 text-[#F4F7FB]">
              <input
                type="checkbox"
                checked={augment}
                onChange={(e) => setAugment(e.target.checked)}
              />
              Train-split augmentation
            </label>
            {augment && (
              <label className="flex items-center gap-2 font-mono text-[#8A97A8]">
                Copies:
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={augmentCopies}
                  onChange={(e) => setAugmentCopies(Number(e.target.value))}
                  className="w-14 rounded border border-white/[0.12] bg-[#10151D] px-2 py-0.5 text-[#F4F7FB]"
                />
              </label>
            )}
          </div>

          {readiness?.reasons.length ? (
            <ul className="max-h-40 space-y-1 overflow-auto rounded border border-[#F6C76A]/35 bg-[#F6C76A]/10 p-3 text-xs text-[#FCE4B3]">
              {readiness.reasons.map((r) => (
                <li key={r}>• {r}</li>
              ))}
            </ul>
          ) : null}

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <Button
              variant="primary"
              className="flex-1"
              disabled={!readiness?.ready || Boolean(activeJob)}
              onClick={() => void startTrainingJob()}
            >
              {activeJob ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Training Running…
                </>
              ) : (
                <>
                  <Rocket className="h-4 w-4" /> Start {effectiveKind.toUpperCase()} Training
                </>
              )}
            </Button>
            {activeJob && (
              <Button
                variant="danger"
                onClick={async () => {
                  await api.cancelTraining();
                  await refresh();
                }}
              >
                <Square className="h-3.5 w-3.5" /> Cancel
              </Button>
            )}
          </div>
        </Panel>

        {/* Live Training Progress, Curves, ONNX Export & Candidate Models */}
        <Panel className="p-5 space-y-4 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
            <div>
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Training Execution &amp; ONNX Export
              </h2>
              <p className="text-xs text-[#8A97A8]">
                {chartJob
                  ? `${chartJob.id} · ${chartJob.dataset_version} · phase: ${chartJob.progress.phase}`
                  : "No training jobs executed yet"}
              </p>
            </div>
            {chartJob && <StatusBadge label={chartJob.status} pulse={chartJob.status === "running"} />}
          </div>

          {chartJob ? (
            <>
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="rounded border border-white/[0.08] bg-[#080B10] p-3">
                  <span className="font-mono text-[10px] uppercase text-[#8A97A8]">Epoch</span>
                  <p className="mt-1 font-mono text-lg font-semibold text-[#F4F7FB]">
                    {chartJob.progress.epoch} / {chartJob.progress.epochs}
                  </p>
                </div>
                <div className="rounded border border-white/[0.08] bg-[#080B10] p-3">
                  <span className="font-mono text-[10px] uppercase text-[#8A97A8]">
                    Best Val Accuracy
                  </span>
                  <p className="mt-1 font-mono text-lg font-semibold text-[#63E6BE]">
                    {chartJob.progress.best_val_accuracy != null
                      ? `${(chartJob.progress.best_val_accuracy * 100).toFixed(1)}%`
                      : "—"}
                  </p>
                </div>
                <div className="rounded border border-white/[0.08] bg-[#080B10] p-3">
                  <span className="font-mono text-[10px] uppercase text-[#8A97A8]">
                    ONNX Export
                  </span>
                  <p className="mt-1 font-mono text-sm font-semibold text-[#F4F7FB]">
                    {chartJob.model_id
                      ? "Registered candidate"
                      : chartJob.status === "failed"
                        ? "Failed"
                        : chartJob.progress.phase === "exporting"
                          ? "Exporting…"
                          : "Pending"}
                  </p>
                </div>
              </div>

              <TrainingCurveChart history={chartJob.progress.history} />

              {(() => {
                const last = chartJob.progress.history[chartJob.progress.history.length - 1];
                if (!last || last.val_macro_f1 == null) return null;
                const f = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
                return (
                  <p className="font-mono text-[11px] text-[#8A97A8]">
                    Epoch {last.epoch} validation · acc {f(last.val_accuracy)} · precision{" "}
                    {f(last.val_macro_precision)} · recall {f(last.val_macro_recall)} · F1{" "}
                    <span className="text-[#63E6BE]">{f(last.val_macro_f1)}</span>
                  </p>
                );
              })()}

              {chartJob.status === "succeeded" && chartJob.model_id && (
                <EvaluationReport modelId={chartJob.model_id} />
              )}

              {chartJob.error && (
                <AlertBanner tone="danger" title="Training Error" message={chartJob.error} />
              )}

              {chartJob.log_tail.length > 0 && (
                <details className="rounded border border-white/[0.08] bg-[#080B10] p-3">
                  <summary className="cursor-pointer font-mono text-xs text-[#8A97A8]">
                    Process log tail ({chartJob.log_tail.length} lines)
                  </summary>
                  <pre className="mt-2 max-h-36 overflow-auto font-mono text-[11px] leading-relaxed text-[#8A97A8]">
                    {chartJob.log_tail.join("\n")}
                  </pre>
                </details>
              )}
            </>
          ) : (
            <EmptyState
              icon={Layers}
              title="No Training Runs Yet"
              description="Configure hyperparameters on the left once at least 2 validated signs meet the minimum sample threshold."
            />
          )}

          {/* Candidate / Deployed Model Versions quick list */}
          <div className="border-t border-white/[0.08] pt-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
                Registered Model Candidates ({models?.versions.length ?? 0})
              </span>
              <button
                type="button"
                onClick={() => navigate("model-intelligence")}
                className="font-mono text-xs text-[#438CFF] hover:underline"
              >
                Full evaluation in Model Intelligence →
              </button>
            </div>
            {models?.versions.length ? (
              <div className="space-y-1.5">
                {models.versions.slice(0, 4).map((m) => (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded border border-white/[0.08] bg-[#080B10] px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <StatusBadge label={m.status} />
                      <span className="font-mono font-medium text-[#F4F7FB]">{m.id}</span>
                      <span className="font-mono text-[11px] text-[#8A97A8]">
                        acc {m.metrics.accuracy != null ? `${(m.metrics.accuracy * 100).toFixed(1)}%` : "—"} ·
                        F1 {m.metrics.macro_f1 != null ? m.metrics.macro_f1.toFixed(3) : "—"}
                      </span>
                    </div>
                    {m.status === "candidate" && (
                      <Button size="sm" variant="mint" onClick={() => void handleDeploy(m.id)}>
                        <CheckCircle2 className="h-3.5 w-3.5" /> Deploy
                      </Button>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-[#8A97A8]">No model versions registered.</p>
            )}
          </div>
        </Panel>
      </div>

      {/* Skeleton Sample Review Modal */}
      <Modal
        open={Boolean(reviewSample)}
        onClose={() => setReviewSample(null)}
        title={reviewSample ? `Sample Review · ${reviewSample.sample.label}` : "Sample Review"}
        subtitle={
          reviewSample
            ? `${reviewSample.sample.kind} · signer ${reviewSample.sample.signer_id} · ${reviewSample.sample.n_frames} frames`
            : undefined
        }
      >
        {reviewSample && (
          <div className="space-y-4">
            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-md border border-white/[0.1] bg-[#080B10] bg-telemetry-grid">
              <LandmarkCanvas
                frame={reviewSample.frames[reviewIdx] ?? null}
                mirrored={false}
                showHands
                showPose
                showFace
                className="h-full w-full"
              />
            </div>
            <div className="flex items-center gap-3">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => setReviewPlaying((p) => !p)}
              >
                {reviewPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {reviewPlaying ? "Pause" : "Play"}
              </Button>
              <input
                type="range"
                min={0}
                max={Math.max(0, reviewSample.frames.length - 1)}
                value={reviewIdx}
                onChange={(e) => {
                  setReviewPlaying(false);
                  setReviewIdx(Number(e.target.value));
                }}
                aria-label="Frame scrubber"
                className="flex-1"
              />
              <span className="font-mono text-xs tabular-nums text-[#8A97A8]">
                {reviewIdx + 1}/{reviewSample.frames.length}
              </span>
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
