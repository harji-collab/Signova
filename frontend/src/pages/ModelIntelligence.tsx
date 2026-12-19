import { useCallback, useEffect, useState } from "react";
import {
  Check,
  CheckCircle2,
  CloudUpload,
  Cpu,
  Download,
  GitCompare,
  MessageSquare,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  X,
} from "lucide-react";
import {
  AlertBanner,
  Button,
  EmptyState,
  LoadingPanel,
  MetricReadout,
  Panel,
  SectionHeader,
  StatusBadge,
  stateToTone,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError } from "../lib/api";
import type {
  AdaptationExportResponse,
  AdaptationStatus,
  EvaluationMetrics,
  FeedbackItem,
  LanguageCode,
  LanguageEvalResponse,
  ModelKind,
  ModelsResponse,
  ModelVersion,
} from "../lib/types";

function formatBytes(bytes: number | null): string {
  if (bytes == null) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function pct(v: number | null | undefined): string {
  return v != null ? `${(v * 100).toFixed(1)}%` : "—";
}

export default function ModelIntelligence() {
  const { userId, systemStatus, profile, refreshCore, navigate } = useApp();

  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [evalData, setEvalData] = useState<EvaluationMetrics | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  const [adaptation, setAdaptation] = useState<AdaptationStatus | null>(null);
  const [feedbackItems, setFeedbackItems] = useState<FeedbackItem[]>([]);
  const [fbFilter, setFbFilter] = useState<"all" | "pending" | "approved" | "rejected">("pending");

  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState<{ tone: "info" | "mint" | "danger" | "warning"; text: string } | null>(null);

  // Language comparison state
  const defaultOllama = String(systemStatus?.components?.llm?.meta?.model ?? "qwen2.5:3b");
  const [baseModel, setBaseModel] = useState(defaultOllama);
  const [adaptedModel, setAdaptedModel] = useState("");
  const [evalLang, setEvalLang] = useState<LanguageCode>("en");
  const [langEval, setLangEval] = useState<LanguageEvalResponse | null>(null);
  const [runningLangEval, setRunningLangEval] = useState(false);

  // Curated example form
  const [exGlosses, setExGlosses] = useState("");
  const [exText, setExText] = useState("");
  const [exSplit, setExSplit] = useState<"train" | "heldout">("heldout");

  // Adaption export / upload
  const [exportRes, setExportRes] = useState<AdaptationExportResponse | null>(null);
  const [confirmUpload, setConfirmUpload] = useState(false);
  const [runAdapt, setRunAdapt] = useState(false);
  const [estimateOnly, setEstimateOnly] = useState(true);

  const loadAll = useCallback(async () => {
    try {
      const [m, ad, fb] = await Promise.all([
        api.models(),
        api.adaptationStatus(),
        api.feedback(fbFilter === "all" ? undefined : fbFilter),
      ]);
      setModels(m);
      setAdaptation(ad);
      setFeedbackItems(fb.items);

      setSelectedModelId((prev) => {
        if (prev && m.versions.some((v) => v.id === prev)) return prev;
        return m.static.deployed?.id ?? m.dynamic.deployed?.id ?? m.versions[0]?.id ?? "";
      });
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setLoading(false);
    }
  }, [fbFilter]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (!selectedModelId) {
      setEvalData(null);
      setEvalError(null);
      return;
    }
    setEvalError(null);
    api
      .evaluation({ model_id: selectedModelId })
      .then((ev) => setEvalData(ev))
      .catch((e: ApiError) => {
        setEvalData(null);
        setEvalError(e.message);
      });
  }, [selectedModelId]);

  const selectedModel: ModelVersion | null =
    models?.versions.find((v) => v.id === selectedModelId) ?? null;

  const deployModel = async (id: string) => {
    try {
      await api.deployModel(id, "Deployed from Model Intelligence");
      setBanner({ tone: "mint", text: `Model ${id} deployed as active classifier.` });
      await loadAll();
      void refreshCore();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const rollback = async (kind: ModelKind) => {
    try {
      const restored = await api.rollbackModel(kind);
      setBanner({ tone: "mint", text: `Rolled back ${kind} model to ${restored.id}.` });
      await loadAll();
      void refreshCore();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const runLanguageComparison = async () => {
    setRunningLangEval(true);
    setBanner(null);
    try {
      const res = await api.evaluateAdaptation({
        base_model: baseModel.trim(),
        adapted_model: adaptedModel.trim() || null,
        target_language: evalLang,
        max_examples: 50,
      });
      setLangEval(res);
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setRunningLangEval(false);
    }
  };

  const addCuratedExample = async () => {
    const glosses = exGlosses
      .split(/[\s,]+/)
      .map((g) => g.trim().toUpperCase())
      .filter(Boolean);
    if (!glosses.length || !exText.trim()) return;
    try {
      await api.addLanguageExample({
        gloss_sequence: glosses,
        target_language: evalLang,
        text: exText.trim(),
        split: exSplit,
      });
      setExGlosses("");
      setExText("");
      setBanner({ tone: "mint", text: `Added ${exSplit} gloss→text example.` });
      await loadAll();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  if (loading && !models) {
    return <LoadingPanel label="Loading model registry, evaluation metrics & adaptation status…" />;
  }

  return (
    <div className="space-y-6">
      <SectionHeader
        code="05 / EVALUATION & ADAPTATION"
        title="Model Intelligence"
        subtitle="Inspect calibrated gesture classifiers, confusion matrices, Adaption Labs dataset pipelines, and human feedback review."
        actions={
          <Button size="sm" variant="secondary" onClick={() => void loadAll()}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
        }
      />

      {banner && <AlertBanner tone={banner.tone} message={banner.text} />}

      {/* Gesture Model Registry & Evaluation */}
      <Panel className="p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-4">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-[#438CFF]" />
            <div>
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Gesture Classifier Registry &amp; Evaluation
              </h2>
              <p className="text-xs text-[#8A97A8]">
                Static MLP &amp; Dynamic GRU ONNX artifacts. Deployment is always manual.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={!models?.static.deployed}
              onClick={() => void rollback("static")}
            >
              <RotateCcw className="h-3.5 w-3.5" /> Rollback Static
            </Button>
            <Button
              size="sm"
              variant="secondary"
              disabled={!models?.dynamic.deployed}
              onClick={() => void rollback("dynamic")}
            >
              <RotateCcw className="h-3.5 w-3.5" /> Rollback Dynamic
            </Button>
          </div>
        </div>

        {!models || models.versions.length === 0 ? (
          <EmptyState
            icon={Cpu}
            title="No Trained Gesture Models Registered"
            description="Record validated sign samples and run a training job in Training Studio to view calibrated evaluation metrics and confusion matrices."
            action={
              <Button variant="primary" size="sm" onClick={() => navigate("training-studio")}>
                Open Training Studio
              </Button>
            }
          />
        ) : (
          <>
            {/* Model Version Selector Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <label className="font-mono text-xs text-[#8A97A8]" htmlFor="model-select">
                  Inspect Model:
                </label>
                <select
                  id="model-select"
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  className="rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-1.5 font-mono text-xs text-[#F4F7FB]"
                >
                  {models.versions.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.id} [{v.status}] · acc {pct(v.metrics.accuracy)}
                    </option>
                  ))}
                </select>
                {selectedModel && <StatusBadge label={selectedModel.status} />}
                {selectedModel?.metrics.signer_independent === false && (
                  <StatusBadge label="same-signer eval (optimistic)" tone="warning" />
                )}
              </div>

              {selectedModel && selectedModel.status === "candidate" && (
                <Button size="sm" variant="mint" onClick={() => void deployModel(selectedModel.id)}>
                  <CheckCircle2 className="h-3.5 w-3.5" /> Deploy Candidate
                </Button>
              )}
            </div>

            {selectedModel && (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <MetricReadout
                  label="Architecture & Version"
                  value={selectedModel.kind === "static" ? "Static MLP" : "Dynamic GRU"}
                  detail={`v${selectedModel.version} · Dataset ${selectedModel.dataset_version}`}
                  tone="accent"
                />
                <MetricReadout
                  label="ONNX Size"
                  value={formatBytes(evalData?.model_size_bytes ?? selectedModel.onnx_size_bytes)}
                  detail={`${selectedModel.labels.length} class labels`}
                />
                <MetricReadout
                  label="Measured Latency"
                  value={
                    evalData?.latency_ms?.mean ??
                    selectedModel.latency_ms_mean ??
                    "—"
                  }
                  unit={evalData?.latency_ms || selectedModel.latency_ms_mean != null ? "ms" : undefined}
                  detail={
                    evalData?.latency_ms
                      ? `p50 ${evalData.latency_ms.p50}ms · p95 ${evalData.latency_ms.p95}ms (${evalData.latency_ms.provider})`
                      : "ONNX Runtime CPU/CUDA"
                  }
                  tone="mint"
                />
                <MetricReadout
                  label="Accuracy / Macro F1"
                  value={pct(evalData?.metrics?.accuracy ?? selectedModel.metrics.accuracy)}
                  detail={`F1 ${pct(evalData?.metrics?.macro_f1 ?? selectedModel.metrics.macro_f1)} · P ${pct(evalData?.metrics?.macro_precision ?? selectedModel.metrics.macro_precision)} · R ${pct(evalData?.metrics?.macro_recall ?? selectedModel.metrics.macro_recall)}`}
                  tone="mint"
                />
              </div>
            )}

            {evalError && <AlertBanner tone="warning" message={evalError} />}

            {evalData && (
              <div className="space-y-4">
                {evalData.warnings.map((w) => (
                  <AlertBanner key={w} tone="warning" message={w} />
                ))}

                {/* Candidate vs Deployed Comparison */}
                {evalData.comparison && (
                  <div className="rounded-md border border-[#438CFF]/35 bg-[#438CFF]/[0.06] p-4 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-[#7BB1FF]">
                        HEAD-TO-HEAD VS DEPLOYED ({evalData.comparison.deployed_model_id})
                      </span>
                      {evalData.comparison.samples != null && (
                        <span className="font-mono text-[#8A97A8]">
                          {evalData.comparison.samples} shared test samples
                        </span>
                      )}
                    </div>
                    {evalData.comparison.error ? (
                      <p className="mt-1 text-[#F6C76A]">{evalData.comparison.error}</p>
                    ) : (
                      <div className="mt-2 flex flex-wrap gap-6 font-mono">
                        <span>
                          Candidate:{" "}
                          <strong className="text-[#63E6BE]">
                            {pct(evalData.comparison.candidate_accuracy)}
                          </strong>
                        </span>
                        <span>
                          Deployed:{" "}
                          <strong className="text-[#F4F7FB]">
                            {pct(evalData.comparison.deployed_accuracy)}
                          </strong>
                        </span>
                      </div>
                    )}
                  </div>
                )}

                <div className="grid gap-4 lg:grid-cols-2">
                  {/* Confusion Matrix Heatmap */}
                  <div className="rounded-md border border-white/[0.08] bg-[#080B10] p-4 space-y-3 overflow-x-auto">
                    <div className="flex items-center justify-between">
                      <h3 className="font-mono text-xs uppercase tracking-wider text-[#8A97A8]">
                        Confusion Matrix (True ↓ / Pred →)
                      </h3>
                      <span className="font-mono text-[11px] text-[#8A97A8]">
                        T={evalData.metrics.temperature ?? "—"} · ECE{" "}
                        {evalData.metrics.ece_calibrated ?? "—"}
                      </span>
                    </div>
                    <table className="w-full border-collapse font-mono text-[11px]">
                      <thead>
                        <tr>
                          <th className="p-1 text-left text-[#8A97A8]"></th>
                          {evalData.confusion_matrix.labels.map((lab) => (
                            <th key={lab} className="p-1 text-center text-[#8A97A8]" title={lab}>
                              {lab.slice(0, 6)}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {evalData.confusion_matrix.matrix.map((row, rIdx) => {
                          const rowSum = Math.max(
                            1,
                            row.reduce((a, b) => a + b, 0),
                          );
                          return (
                            <tr key={evalData.confusion_matrix.labels[rIdx]}>
                              <td className="pr-2 py-1 font-semibold text-[#F4F7FB]">
                                {evalData.confusion_matrix.labels[rIdx]}
                              </td>
                              {row.map((val, cIdx) => {
                                const ratio = val / rowSum;
                                const isDiag = rIdx === cIdx;
                                const bg =
                                  val === 0
                                    ? "bg-[#10151D]"
                                    : isDiag
                                      ? ratio > 0.7
                                        ? "bg-[#63E6BE]/35 text-[#F4F7FB]"
                                        : "bg-[#438CFF]/30 text-[#F4F7FB]"
                                      : "bg-[#FF626E]/30 text-[#FFD0D4]";
                                return (
                                  <td
                                    key={cIdx}
                                    className={`border border-white/[0.06] px-2 py-1.5 text-center tabular-nums ${bg}`}
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {/* Per-Class Metrics */}
                  <div className="rounded-md border border-white/[0.08] bg-[#080B10] p-4 space-y-3 overflow-x-auto">
                    <h3 className="font-mono text-xs uppercase tracking-wider text-[#8A97A8]">
                      Per-Class Precision / Recall / F1
                    </h3>
                    <table className="w-full text-left font-mono text-xs">
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[#8A97A8]">
                          <th className="py-1.5">Label</th>
                          <th className="py-1.5">Prec</th>
                          <th className="py-1.5">Rec</th>
                          <th className="py-1.5">F1</th>
                          <th className="py-1.5 text-right">Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {evalData.per_class.map((c) => (
                          <tr key={c.label} className="border-b border-white/[0.04]">
                            <td className="py-1.5 font-semibold text-[#F4F7FB]">{c.label}</td>
                            <td className="py-1.5 text-[#8A97A8]">{pct(c.precision)}</td>
                            <td className="py-1.5 text-[#8A97A8]">{pct(c.recall)}</td>
                            <td className="py-1.5 text-[#63E6BE]">{pct(c.f1)}</td>
                            <td className="py-1.5 text-right text-[#8A97A8]">{c.support}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </Panel>

      {/* Middle Row: Baseline vs Adapted LLM Comparison + Adaption Labs Integration */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Baseline vs Adapted Language Model Comparison */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <GitCompare className="h-4 w-4 text-[#63E6BE]" />
            <div>
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Baseline vs Adapted Language Evaluation
              </h2>
              <p className="text-xs text-[#8A97A8]">
                Evaluates local Ollama models on held-out gloss→text examples.
              </p>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Base Ollama Tag</span>
              <input
                value={baseModel}
                onChange={(e) => setBaseModel(e.target.value)}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 font-mono text-xs text-[#F4F7FB]"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Adapted Tag (optional)</span>
              <input
                value={adaptedModel}
                onChange={(e) => setAdaptedModel(e.target.value)}
                placeholder="e.g. signova-adapted"
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 font-mono text-xs text-[#F4F7FB]"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-[#8A97A8]">Language</span>
              <select
                value={evalLang}
                onChange={(e) => setEvalLang(e.target.value as LanguageCode)}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
              >
                <option value="en">English (en)</option>
                <option value="ta">Tamil (ta)</option>
              </select>
            </label>
          </div>

          <Button
            size="sm"
            variant="primary"
            disabled={!baseModel.trim() || runningLangEval}
            onClick={() => void runLanguageComparison()}
          >
            <Play className="h-3.5 w-3.5" />
            {runningLangEval ? "Evaluating on Held-Out Set…" : "Run Held-Out Comparison"}
          </Button>

          {langEval && (
            <div className="grid gap-3 sm:grid-cols-2">
              {[
                { label: "Baseline", data: langEval.base },
                { label: "Adapted", data: langEval.adapted },
              ]
                .filter((x) => Boolean(x.data))
                .map(({ label, data }) => (
                  <div
                    key={label}
                    className="rounded border border-white/[0.08] bg-[#080B10] p-3 text-xs space-y-1.5"
                  >
                    <p className="font-mono font-semibold text-[#F4F7FB]">
                      {label}: {data!.model}
                    </p>
                    {data!.error ? (
                      <p className="text-[#FF626E]">{data!.error}</p>
                    ) : (
                      <dl className="space-y-1 font-mono text-[11px] text-[#8A97A8]">
                        <div className="flex justify-between">
                          <dt>Semantic preservation</dt>
                          <dd className="text-[#63E6BE]">{pct(data!.semantic_preservation)}</dd>
                        </div>
                        <div className="flex justify-between">
                          <dt>Unsupported token rate</dt>
                          <dd className="text-[#F4F7FB]">{pct(data!.unsupported_token_rate)}</dd>
                        </div>
                        <div className="flex justify-between">
                          <dt>chrF / Exact match</dt>
                          <dd className="text-[#F4F7FB]">
                            {data!.chrf?.toFixed(2) ?? "—"} / {pct(data!.exact_match)}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt>Mean latency</dt>
                          <dd className="text-[#F4F7FB]">{data!.latency_ms?.toFixed(0) ?? "—"} ms</dd>
                        </div>
                      </dl>
                    )}
                  </div>
                ))}
            </div>
          )}

          {/* Add Curated Language Example */}
          <div className="border-t border-white/[0.08] pt-3 space-y-2">
            <p className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
              Add Curated Gloss→Text Example ({adaptation?.examples?.train ?? 0} train ·{" "}
              {adaptation?.examples?.heldout ?? 0} held-out)
            </p>
            <div className="grid gap-2 sm:grid-cols-3">
              <input
                value={exGlosses}
                onChange={(e) => setExGlosses(e.target.value)}
                placeholder="Glosses e.g. I WATER WANT"
                className="rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 font-mono text-xs text-[#F4F7FB]"
              />
              <input
                value={exText}
                onChange={(e) => setExText(e.target.value)}
                placeholder="Target sentence"
                className="rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
              />
              <div className="flex gap-1.5">
                <select
                  value={exSplit}
                  onChange={(e) => setExSplit(e.target.value as "train" | "heldout")}
                  className="rounded border border-white/[0.12] bg-[#080B10] px-2 py-1.5 text-xs text-[#F4F7FB]"
                >
                  <option value="heldout">heldout</option>
                  <option value="train">train</option>
                </select>
                <Button size="sm" variant="secondary" onClick={() => void addCuratedExample()}>
                  Add
                </Button>
              </div>
            </div>
          </div>
        </Panel>

        {/* Adaption Labs Integration Panel */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-white/[0.08] pb-3">
            <div>
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Adaption Labs Integration
              </h2>
              <p className="text-xs text-[#8A97A8]">
                Optional cloud dataset optimization &amp; model adaptation (strictly opt-in).
              </p>
            </div>
            {adaptation && (
              <StatusBadge
                label={adaptation.state}
                tone={stateToTone(adaptation.state)}
              />
            )}
          </div>

          {adaptation && (
            <>
              <div className="rounded border border-white/[0.08] bg-[#080B10] p-3 text-xs space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[#F4F7FB]">{adaptation.message}</span>
                  <span className="font-mono text-[11px] text-[#8A97A8]">
                    SDK: {adaptation.sdk_installed ? adaptation.sdk_version ?? "installed" : "not installed"}
                  </span>
                </div>
                {adaptation.setup_steps.length > 0 && (
                  <ol className="list-decimal space-y-1 pl-4 text-[11px] text-[#F6C76A]">
                    {adaptation.setup_steps.map((step) => (
                      <li key={step}>{step}</li>
                    ))}
                  </ol>
                )}
              </div>

              {/* Local Export & Consented External Upload */}
              <div className="space-y-2.5 rounded border border-white/[0.08] bg-[#080B10] p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-[#8A97A8]">
                    Examples: {adaptation.examples.total ?? 0} total ·{" "}
                    {adaptation.examples.consented_corrections ?? 0} consented
                  </span>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={async () => {
                      try {
                        const r = await api.exportAdaptationDataset();
                        setExportRes(r);
                        setBanner({
                          tone: "mint",
                          text: `Exported ${r.train} train and ${r.heldout} held-out rows locally.`,
                        });
                      } catch (e) {
                        setBanner({ tone: "danger", text: (e as ApiError).message });
                      }
                    }}
                  >
                    <Download className="h-3.5 w-3.5" /> Export Local JSONL
                  </Button>
                </div>

                {exportRes && (
                  <p className="font-mono text-[11px] text-[#63E6BE]">
                    {exportRes.note} ({exportRes.train} train, {exportRes.heldout} heldout)
                  </p>
                )}

                <div className="border-t border-white/[0.06] pt-2.5 space-y-2">
                  <label className="flex items-center gap-2 text-[#8A97A8]">
                    <input
                      type="checkbox"
                      checked={confirmUpload}
                      onChange={(e) => setConfirmUpload(e.target.checked)}
                    />
                    Confirm sending TRAIN split off this machine (profile consent:{" "}
                    <strong className={profile?.consent_external_upload ? "text-[#63E6BE]" : "text-[#FF626E]"}>
                      {profile?.consent_external_upload ? "granted" : "off in Settings"}
                    </strong>
                    )
                  </label>
                  <div className="flex flex-wrap items-center gap-3">
                    <label className="flex items-center gap-1.5 text-[#8A97A8]">
                      <input
                        type="checkbox"
                        checked={runAdapt}
                        onChange={(e) => setRunAdapt(e.target.checked)}
                      />
                      Run adapt job
                    </label>
                    <label className="flex items-center gap-1.5 text-[#8A97A8]">
                      <input
                        type="checkbox"
                        checked={estimateOnly}
                        onChange={(e) => setEstimateOnly(e.target.checked)}
                      />
                      Estimate only
                    </label>
                    <Button
                      size="sm"
                      variant="primary"
                      className="ml-auto"
                      disabled={adaptation.state !== "ready" || !confirmUpload || !profile?.consent_external_upload}
                      onClick={async () => {
                        try {
                          await api.uploadAdaptationDataset(
                            {
                              confirm_external_upload: true,
                              run_adapt: runAdapt,
                              estimate_only: estimateOnly,
                            },
                            userId,
                          );
                          setConfirmUpload(false);
                          await loadAll();
                        } catch (e) {
                          setBanner({ tone: "danger", text: (e as ApiError).message });
                        }
                      }}
                    >
                      <CloudUpload className="h-3.5 w-3.5" /> Upload to Adaption Labs
                    </Button>
                  </div>
                </div>
              </div>

              {/* Adaptation Jobs */}
              <div className="space-y-2">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
                  Optimization Jobs ({adaptation.jobs.length})
                </span>
                {adaptation.jobs.length === 0 ? (
                  <p className="text-xs text-[#8A97A8]">No Adaption Labs jobs recorded.</p>
                ) : (
                  <div className="max-h-40 space-y-1.5 overflow-y-auto">
                    {adaptation.jobs.map((job) => (
                      <div
                        key={job.id}
                        className="flex items-center justify-between rounded border border-white/[0.08] bg-[#080B10] px-3 py-2 text-xs"
                      >
                        <div>
                          <span className="font-mono font-medium text-[#F4F7FB]">
                            {job.operation} · {job.status}
                          </span>
                          {job.error && <p className="text-[11px] text-[#FF626E]">{job.error}</p>}
                        </div>
                        {job.remote_id && (
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={async () => {
                              await api.refreshAdaptationJob(job.id);
                              await loadAll();
                            }}
                          >
                            <RefreshCw className="h-3 w-3" />
                          </Button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </Panel>
      </div>

      {/* Feedback Review Queue */}
      <Panel className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
          <div className="flex items-center gap-2">
            <MessageSquare className="h-4 w-4 text-[#438CFF]" />
            <div>
              <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                Feedback Review Queue
              </h2>
              <p className="text-xs text-[#8A97A8]">
                User corrections require explicit approval before entering training datasets or adaptation examples.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {(["pending", "approved", "rejected", "all"] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setFbFilter(f)}
                className={`rounded border px-2.5 py-1 font-mono text-xs capitalize ${
                  fbFilter === f
                    ? "border-[#438CFF] bg-[#438CFF]/15 text-[#F4F7FB]"
                    : "border-white/[0.1] bg-[#080B10] text-[#8A97A8]"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        {feedbackItems.length === 0 ? (
          <EmptyState
            icon={ShieldAlert}
            title={`No ${fbFilter === "all" ? "" : fbFilter} feedback items`}
            description="When users correct uncertain gesture predictions or sentence outputs with consent enabled, items appear here for review."
          />
        ) : (
          <div className="space-y-2">
            {feedbackItems.map((item) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-white/[0.08] bg-[#080B10] p-3 text-xs"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusBadge label={item.status} />
                    <span className="font-mono text-[#8A97A8]">{item.kind}</span>
                    <span className="font-mono font-semibold text-[#F4F7FB]">
                      {item.predicted ?? "—"} → {item.corrected}
                    </span>
                  </div>
                  <p className="font-mono text-[11px] text-[#8A97A8]">
                    Landmarks: {item.has_landmarks ? "yes" : "no"} · Training consent:{" "}
                    {item.consent_training ? "yes" : "no"} · Adaptation consent:{" "}
                    {item.consent_adaptation ? "yes" : "no"}
                  </p>
                </div>

                {item.status === "pending" && (
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant="mint"
                      onClick={async () => {
                        await api.reviewFeedback(item.id, { decision: "approve" });
                        await loadAll();
                      }}
                    >
                      <Check className="h-3.5 w-3.5" /> Approve
                    </Button>
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={async () => {
                        await api.reviewFeedback(item.id, { decision: "reject" });
                        await loadAll();
                      }}
                    >
                      <X className="h-3.5 w-3.5" /> Reject
                    </Button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
