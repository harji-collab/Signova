import { motion } from "framer-motion";
import {
  ArrowRight,
  BookOpen,
  Camera,
  CheckCircle2,
  Cpu,
  Database,
  Hand,
  Mic,
  Shield,
  Terminal,
} from "lucide-react";
import {
  AlertBanner,
  Button,
  LoadingPanel,
  MetricReadout,
  Panel,
  SectionHeader,
  StatusBadge,
  stateToTone,
} from "../components/ui";
import { useApp } from "../context/AppContext";

export default function Overview() {
  const {
    navigate,
    systemStatus,
    models,
    vocabulary,
    devices,
    measuredLatency,
    loadingCore,
  } = useApp();

  if (loadingCore && !systemStatus) {
    return <LoadingPanel label="Probing SIGNOVA runtime, hardware & model registry…" />;
  }

  const comps = systemStatus?.components ?? {};
  const llm = comps.llm;
  const staticComp = comps.static_model;
  const dynamicComp = comps.dynamic_model;
  const speechComp = comps.speech;
  const vocabSummary = vocabulary?.summary;

  const cameraLabel = !devices.supported
    ? "Unsupported"
    : !devices.secureContext
      ? "Insecure ctx"
      : devices.cameras.length > 0
        ? `${devices.cameras.length} detected`
        : "No device / unpermitted";

  const cameraTone = !devices.supported || !devices.secureContext
    ? "danger"
    : devices.cameras.length > 0
      ? "mint"
      : "warning";

  const bothModelsDeployed =
    models?.static.state === "deployed" && models?.dynamic.state === "deployed";
  const anyModelDeployed =
    models?.static.state === "deployed" || models?.dynamic.state === "deployed";

  const readinessLabel = !systemStatus
    ? "Offline"
    : bothModelsDeployed && (vocabSummary?.usable ?? 0) > 0
      ? "Operational"
      : anyModelDeployed
        ? "Partial"
        : "Training Required";

  const readinessTone = !systemStatus
    ? "danger"
    : bothModelsDeployed && (vocabSummary?.usable ?? 0) > 0
      ? "mint"
      : anyModelDeployed
        ? "accent"
        : "warning";

  const pipelineStages = [
    {
      step: "01",
      title: "Browser Edge",
      sub: "MediaPipe 21×2 hand + pose + 17-pt face · Audio buffer",
      status: devices.cameras.length > 0 ? "ready" : "waiting",
      note: "Raw camera & audio never leave device",
    },
    {
      step: "02",
      title: "Transport & Gate",
      sub: "WS /ws/recognition (bounded queue) · REST API",
      status: systemStatus ? "ready" : "unavailable",
      note: "64 KB frame cap · single session",
    },
    {
      step: "03",
      title: "ONNX Inference",
      sub: "Static MLP + Dynamic GRU · Temp-calibrated",
      status: anyModelDeployed ? "ready" : "untrained",
      note: measuredLatency ? `${measuredLatency.value} ms measured` : "No model deployed",
    },
    {
      step: "04",
      title: "Language Layer",
      sub: `Rule-based fallback + ${String(llm?.meta?.model ?? "Ollama LLM")}`,
      status: llm?.state ?? "unknown",
      note: "Confirmed glosses stay source of truth",
    },
    {
      step: "05",
      title: "Accessible Output",
      sub: "Web SpeechSynthesis (EN/TA) + Validated Sign Assets",
      status: comps.sign_assets?.state ?? "untrained",
      note: "Unverified signs marked explicitly",
    },
  ];

  return (
    <div className="space-y-6">
      <SectionHeader
        code="01 / SYSTEM OVERVIEW"
        title="Bidirectional Indian Sign Language Platform"
        subtitle="Offline-first landmark recognition, validated sign playback, and transparent local ML lifecycle."
        actions={
          <>
            <Button variant="secondary" size="sm" onClick={() => navigate("sign-dictionary")}>
              <BookOpen className="h-3.5 w-3.5" />
              What can I sign?
            </Button>
            <Button variant="primary" size="sm" onClick={() => navigate("training-studio")}>
              <Database className="h-3.5 w-3.5" />
              Training Studio
            </Button>
          </>
        }
      />

      {/* Primary Entry Points */}
      <div className="grid gap-4 md:grid-cols-2">
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2 }}
        >
          <Panel tactical className="flex h-full flex-col justify-between p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#438CFF]">
                  <Hand className="h-4 w-4" /> Mode A · Recognition
                </span>
                <StatusBadge
                  label={anyModelDeployed ? "models ready" : "untrained"}
                  tone={anyModelDeployed ? "mint" : "warning"}
                />
              </div>
              <h2 className="font-display text-xl font-semibold text-[#F4F7FB]">
                Sign to Voice
              </h2>
              <p className="text-sm leading-relaxed text-[#8A97A8]">
                Stream in-browser hand, pose, and face landmarks over WebSocket for real-time
                static &amp; dynamic ISL classification, confidence-gated token confirmation, and
                English or Tamil speech synthesis.
              </p>
            </div>
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-4">
              <span className="font-mono text-xs text-[#8A97A8]">
                Static: {models?.static.deployed?.id ?? "untrained"} · Dynamic:{" "}
                {models?.dynamic.deployed?.id ?? "untrained"}
              </span>
              <Button variant="primary" onClick={() => navigate("sign-to-voice")}>
                Launch Sign to Voice
                <ArrowRight className="h-4 w-4" />
              </Button>
            </div>
          </Panel>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2, delay: 0.05 }}
        >
          <Panel tactical className="flex h-full flex-col justify-between p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#63E6BE]">
                  <Mic className="h-4 w-4" /> Mode B · Translation
                </span>
                <StatusBadge
                  label={speechComp?.state ?? "unknown"}
                  tone={stateToTone(speechComp?.state ?? "neutral")}
                />
              </div>
              <h2 className="font-display text-xl font-semibold text-[#F4F7FB]">
                Voice to Sign
              </h2>
              <p className="text-sm leading-relaxed text-[#8A97A8]">
                Capture microphone audio for local Faster-Whisper transcription or type English /
                Tamil text directly. Translates into constrained ISL glosses with validated sign
                video playback and explicit fallback notices.
              </p>
            </div>
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-4">
              <span className="font-mono text-xs text-[#8A97A8]">
                Validated assets: {String(comps.sign_assets?.detail ?? "checking…").split(";")[0]}
              </span>
              <Button variant="mint" onClick={() => navigate("voice-to-sign")}>
                Launch Voice to Sign
                <ArrowRight className="h-4 w-4" />
              </Button>
            </div>
          </Panel>
        </motion.div>
      </div>

      {/* Measured Telemetry Strip (No Fabricated Statistics) */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <MetricReadout
          label="System Readiness"
          value={readinessLabel}
          tone={readinessTone}
          detail={
            bothModelsDeployed
              ? "Static + Dynamic deployed"
              : anyModelDeployed
                ? "One model kind deployed"
                : "Train models in Studio"
          }
        />
        <MetricReadout
          label="Camera Availability"
          value={cameraLabel}
          tone={cameraTone}
          detail={
            devices.cameras[0]?.label
              ? devices.cameras[0].label
              : "Browser MediaDevices API"
          }
        />
        <MetricReadout
          label="Ollama Local LLM"
          value={llm ? llm.state.toUpperCase() : "—"}
          tone={stateToTone(llm?.state ?? "neutral")}
          detail={
            llm?.meta?.model
              ? `Model: ${String(llm.meta.model)}`
              : llm?.detail || "Rule-based fallback active"
          }
        />
        <MetricReadout
          label="Usable Vocabulary"
          value={vocabSummary ? `${vocabSummary.usable}/${vocabSummary.total}` : "—"}
          tone={(vocabSummary?.usable ?? 0) > 0 ? "mint" : "warning"}
          detail={
            vocabSummary
              ? `${vocabSummary.validated} validated · strict=${vocabSummary.strict_mode}`
              : "Vocabulary unavailable"
          }
        />
        <MetricReadout
          label="Measured Inference"
          value={measuredLatency ? measuredLatency.value : "—"}
          unit={measuredLatency ? "ms" : undefined}
          tone={measuredLatency ? "accent" : "neutral"}
          detail={
            measuredLatency
              ? measuredLatency.source
              : "Run recognition or train a model to measure"
          }
        />
      </div>

      {/* Compact Architecture Visualization */}
      <Panel className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Privacy-Preserving Runtime Architecture
            </h2>
            <p className="text-xs text-[#8A97A8]">
              Landmarks are extracted locally in WebAssembly; raw video and audio remain in browser memory.
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded border border-[#63E6BE]/30 bg-[#63E6BE]/10 px-2.5 py-1 font-mono text-[11px] text-[#63E6BE]">
            <Shield className="h-3.5 w-3.5" />
            OFFLINE-FIRST PIPELINE
          </span>
        </div>

        <div className="grid gap-3 md:grid-cols-5">
          {pipelineStages.map((stage, i) => (
            <div key={stage.step} className="relative flex flex-col justify-between rounded-md border border-white/[0.08] bg-[#080B10] p-3.5">
              <div>
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-semibold text-[#438CFF]">
                    STAGE {stage.step}
                  </span>
                  <StatusBadge label={stage.status} />
                </div>
                <h3 className="mt-2 font-display text-sm font-semibold text-[#F4F7FB]">
                  {stage.title}
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-[#8A97A8]">{stage.sub}</p>
              </div>
              <p className="mt-3 border-t border-white/[0.06] pt-2 font-mono text-[10px] text-[#8A97A8]">
                {stage.note}
              </p>
              {i < pipelineStages.length - 1 && (
                <ArrowRight
                  aria-hidden="true"
                  className="hidden md:block absolute -right-2.5 top-1/2 z-10 h-4 w-4 -translate-y-1/2 rounded-full bg-[#10151D] text-[#438CFF]"
                />
              )}
            </div>
          ))}
        </div>
      </Panel>

      {/* Model Readiness & Subsystem Matrix */}
      <div className="grid gap-4 lg:grid-cols-3">
        <Panel className="p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Component &amp; Model Readiness
            </h2>
            {systemStatus?.hardware && (
              <span className="font-mono text-[11px] text-[#8A97A8]">
                {systemStatus.hardware.cuda_available
                  ? `CUDA: ${systemStatus.hardware.cuda_device}`
                  : "CPU mode"}{" "}
                · Py {systemStatus.hardware.python}
              </span>
            )}
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            {Object.entries(comps).map(([key, comp]) => (
              <div
                key={key}
                className="rounded-md border border-white/[0.08] bg-[#080B10] p-3.5 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-[#F4F7FB]">{comp.name}</span>
                  <StatusBadge label={comp.state} />
                </div>
                <p className="text-xs leading-relaxed text-[#8A97A8]">{comp.detail}</p>
                {comp.setup_steps.length > 0 && (
                  <details className="rounded border border-white/[0.06] bg-[#10151D] px-2.5 py-1.5 text-xs">
                    <summary className="cursor-pointer font-mono text-[11px] text-[#F6C76A]">
                      Setup steps ({comp.setup_steps.length})
                    </summary>
                    <ol className="mt-1.5 list-decimal space-y-1 pl-4 text-[11px] text-[#8A97A8]">
                      {comp.setup_steps.map((s) => (
                        <li key={s}>{s}</li>
                      ))}
                    </ol>
                  </details>
                )}
              </div>
            ))}
          </div>
        </Panel>

        {/* Hardware & Product Scope Honesty */}
        <div className="space-y-4">
          <Panel className="p-5 space-y-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#438CFF]" />
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Runtime Environment
              </h2>
            </div>
            {systemStatus ? (
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between border-b border-white/[0.06] pb-1.5">
                  <dt className="text-[#8A97A8]">Platform</dt>
                  <dd className="font-mono text-[#F4F7FB] truncate max-w-[190px]" title={systemStatus.hardware.platform}>
                    {systemStatus.hardware.platform}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-white/[0.06] pb-1.5">
                  <dt className="text-[#8A97A8]">PyTorch</dt>
                  <dd className="font-mono text-[#F4F7FB]">
                    {systemStatus.hardware.torch_version ?? "not installed"}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-white/[0.06] pb-1.5">
                  <dt className="text-[#8A97A8]">ONNX Providers</dt>
                  <dd className="font-mono text-[#F4F7FB] truncate max-w-[180px]">
                    {systemStatus.hardware.onnxruntime_providers.join(", ") || "none"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#8A97A8]">Static / Dynamic</dt>
                  <dd className="font-mono text-[#F4F7FB]">
                    {staticComp?.state ?? "—"} / {dynamicComp?.state ?? "—"}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="text-xs text-[#8A97A8]">Connect backend to inspect hardware.</p>
            )}
          </Panel>

          <Panel className="p-5 space-y-3">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-[#F6C76A]" />
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Scope &amp; Honest Guarantees
              </h2>
            </div>
            {systemStatus?.limitations?.length ? (
              <ul className="space-y-2 text-xs leading-relaxed text-[#8A97A8]">
                {systemStatus.limitations.map((lim) => (
                  <li key={lim} className="flex items-start gap-2">
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#438CFF]" />
                    <span>{lim}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <AlertBanner
                tone="info"
                message="SIGNOVA never fabricates models, metrics, or unrestricted ISL translations."
              />
            )}
            <div className="flex items-center gap-2 pt-1 text-[11px] text-[#8A97A8]">
              <Camera className="h-3.5 w-3.5 text-[#63E6BE]" />
              <span>MediaPipe models execute locally in browser WASM/WebGL.</span>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
