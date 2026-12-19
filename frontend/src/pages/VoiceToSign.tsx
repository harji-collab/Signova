import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Loader2,
  Mic,
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Square,
  Type,
} from "lucide-react";
import {
  AlertBanner,
  Button,
  EmptyState,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError, mediaUrl } from "../lib/api";
import { AudioRecorder } from "../lib/speech";
import type { LanguageCode, TextToGlossResponse } from "../lib/types";

type RecStatus = "idle" | "recording" | "transcribing" | "ready" | "error";

function formatTimer(ms: number): string {
  const tenths = Math.floor(ms / 100) % 10;
  const totalSec = Math.floor(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export default function VoiceToSign() {
  const { profile, prefs, updatePrefs, devices, refreshDevices } = useApp();

  const recorderRef = useRef(new AudioRecorder());
  const audioCtxRef = useRef<AudioContext | null>(null);
  const animRef = useRef<number>();
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [recStatus, setRecStatus] = useState<RecStatus>("idle");
  const [elapsedMs, setElapsedMs] = useState(0);
  const [lang, setLang] = useState<LanguageCode>(profile?.preferred_language ?? "en");
  const [text, setText] = useState("");
  const [translating, setTranslating] = useState(false);
  const [result, setResult] = useState<TextToGlossResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [transcriptionMeta, setTranscriptionMeta] = useState<{
    model: string;
    device: string;
    latency_ms: number;
    duration_s: number;
  } | null>(null);

  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(prefs.playbackSpeed || 1);

  useEffect(() => {
    if (profile?.preferred_language) setLang(profile.preferred_language);
  }, [profile?.preferred_language]);

  const stopAudioVisualizer = useCallback(() => {
    if (animRef.current) cancelAnimationFrame(animRef.current);
    animRef.current = undefined;
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    const canvas = waveCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = "rgba(138, 151, 168, 0.25)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(0, canvas.height / 2);
        ctx.lineTo(canvas.width, canvas.height / 2);
        ctx.stroke();
      }
    }
  }, []);

  // Draw baseline when mounted
  useEffect(() => {
    stopAudioVisualizer();
    return () => {
      stopAudioVisualizer();
      recorderRef.current.cancel();
    };
  }, [stopAudioVisualizer]);

  // Recording timer
  useEffect(() => {
    if (recStatus !== "recording") return;
    const started = Date.now();
    setElapsedMs(0);
    const id = window.setInterval(() => setElapsedMs(Date.now() - started), 100);
    return () => window.clearInterval(id);
  }, [recStatus]);

  const startVisualizer = (stream: MediaStream) => {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    try {
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      source.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);

      const draw = () => {
        animRef.current = requestAnimationFrame(draw);
        const canvas = waveCanvasRef.current;
        if (!canvas) return;
        const c = canvas.getContext("2d");
        if (!c) return;
        analyser.getByteTimeDomainData(data);
        c.clearRect(0, 0, canvas.width, canvas.height);

        c.strokeStyle = "#63E6BE";
        c.lineWidth = 2;
        c.beginPath();
        const slice = canvas.width / data.length;
        let x = 0;
        for (let i = 0; i < data.length; i++) {
          const v = data[i] / 128.0;
          const y = (v * canvas.height) / 2;
          if (i === 0) c.moveTo(x, y);
          else c.lineTo(x, y);
          x += slice;
        }
        c.lineTo(canvas.width, canvas.height / 2);
        c.stroke();
      };
      animRef.current = requestAnimationFrame(draw);
    } catch {
      /* AudioContext unavailable in restricted test env */
    }
  };

  const toggleRecord = async () => {
    setError(null);
    setWarnings([]);
    if (recStatus !== "recording") {
      try {
        const stream = await recorderRef.current.start(30_000, prefs.micId || undefined);
        setRecStatus("recording");
        startVisualizer(stream);
        void refreshDevices();
      } catch (e) {
        setRecStatus("error");
        setError((e as Error).message);
      }
      return;
    }

    setRecStatus("transcribing");
    stopAudioVisualizer();
    try {
      const blob = await recorderRef.current.stop();
      const resp = await api.transcribe(blob, lang);
      setText(resp.text);
      setTranscriptionMeta({
        model: resp.model,
        device: resp.device,
        latency_ms: resp.latency_ms,
        duration_s: resp.duration_s,
      });
      if (resp.warnings.length) setWarnings(resp.warnings);
      setRecStatus("ready");
    } catch (e) {
      setRecStatus("error");
      setError((e as ApiError).message);
    }
  };

  const convert = async () => {
    if (!text.trim()) return;
    setTranslating(true);
    setError(null);
    setWarnings([]);
    try {
      const r = await api.textToGloss({
        text: text.trim(),
        source_language: lang,
        use_llm: prefs.useLlmTextToGloss,
      });
      setResult(r);
      setIdx(0);
      setPlaying(r.playback.items.length > 0);
      if (r.warnings.length) setWarnings(r.warnings);
    } catch (e) {
      setError((e as ApiError).message);
    } finally {
      setTranslating(false);
    }
  };

  const items = result?.playback.items ?? [];
  const currentItem = items[idx] ?? null;

  useEffect(() => {
    if (!playing || !currentItem) return;
    const t = window.setTimeout(() => {
      if (idx < items.length - 1) setIdx((prev) => prev + 1);
      else setPlaying(false);
    }, Math.max(250, currentItem.duration_ms / speed));
    return () => window.clearTimeout(t);
  }, [playing, idx, currentItem, items.length, speed]);

  // Token index mapping to playback items (note: fingerspelling expands a word into multiple letter items)
  const activeGlossOrText = currentItem?.gloss ?? currentItem?.source_text ?? null;

  return (
    <div className="space-y-6">
      <SectionHeader
        code="03 / SPEECH & TEXT TO SIGN"
        title="Voice to Sign Workspace"
        subtitle="Record speech via local Faster-Whisper or enter text directly. Only verified sign assets play as signs; unsupported words are labelled explicitly."
      />

      {error && <AlertBanner tone="danger" title="Audio / Translation Error" message={error} />}
      {warnings.map((w) => (
        <AlertBanner key={w} tone="warning" message={w} />
      ))}

      <div className="grid gap-5 xl:grid-cols-12">
        {/* Left Column: Microphone Recorder + Text Alternative */}
        <div className="space-y-4 xl:col-span-5">
          {/* Microphone Waveform Panel */}
          <Panel className="p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Mic className="h-4 w-4 text-[#63E6BE]" />
                <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                  Speech Capture
                </h2>
              </div>
              <StatusBadge
                label={recStatus}
                tone={
                  recStatus === "recording"
                    ? "danger"
                    : recStatus === "transcribing"
                      ? "accent"
                      : recStatus === "ready"
                        ? "mint"
                        : recStatus === "error"
                          ? "danger"
                          : "neutral"
                }
                pulse={recStatus === "recording" || recStatus === "transcribing"}
              />
            </div>

            {/* Live Waveform Canvas */}
            <div className="rounded-md border border-white/[0.1] bg-[#080B10] p-3">
              <div className="mb-2 flex items-center justify-between font-mono text-xs">
                <span className="text-[#8A97A8]">
                  {recStatus === "recording"
                    ? "CAPTURING AUDIO STREAM"
                    : recStatus === "transcribing"
                      ? "TRANSCRIBING LOCALLY…"
                      : "MICROPHONE STANDBY"}
                </span>
                <span className="tabular-nums text-[#F4F7FB]">
                  {formatTimer(elapsedMs)}
                </span>
              </div>
              <canvas
                ref={waveCanvasRef}
                width={420}
                height={76}
                aria-label="Live microphone audio waveform"
                className="h-[76px] w-full rounded bg-[#080B10]"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant={recStatus === "recording" ? "danger" : "mint"}
                onClick={() => void toggleRecord()}
                disabled={recStatus === "transcribing"}
              >
                {recStatus === "recording" ? (
                  <>
                    <Square className="h-3.5 w-3.5" /> Stop &amp; Transcribe
                  </>
                ) : recStatus === "transcribing" ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" /> Transcribing…
                  </>
                ) : (
                  <>
                    <Mic className="h-3.5 w-3.5" /> Record Speech
                  </>
                )}
              </Button>

              <select
                aria-label="Microphone device"
                value={prefs.micId}
                onChange={(e) => updatePrefs({ micId: e.target.value })}
                className="min-w-[150px] flex-1 rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
              >
                <option value="">Default microphone</option>
                {devices.microphones.map((m, i) => (
                  <option key={m.deviceId || i} value={m.deviceId}>
                    {m.label || `Microphone ${i + 1}`}
                  </option>
                ))}
              </select>
            </div>

            {transcriptionMeta && (
              <p className="font-mono text-[11px] text-[#8A97A8]">
                Whisper {transcriptionMeta.model} ({transcriptionMeta.device}) ·{" "}
                {transcriptionMeta.duration_s.toFixed(1)}s clip ·{" "}
                {transcriptionMeta.latency_ms.toFixed(0)} ms
              </p>
            )}
          </Panel>

          {/* Editable Transcription / Direct Text Input */}
          <Panel className="p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Type className="h-4 w-4 text-[#438CFF]" />
                <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                  Text Input &amp; Language
                </h2>
              </div>
              <span className="font-mono text-[11px] text-[#8A97A8]">{text.length}/500</span>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <select
                aria-label="Source language"
                value={lang}
                onChange={(e) => setLang(e.target.value as LanguageCode)}
                className="rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-1.5 text-xs text-[#F4F7FB]"
              >
                <option value="en">English (en)</option>
                <option value="ta">Tamil (ta)</option>
              </select>

              <label className="inline-flex items-center gap-1.5 text-xs text-[#8A97A8]">
                <input
                  type="checkbox"
                  checked={prefs.useLlmTextToGloss}
                  onChange={(e) => updatePrefs({ useLlmTextToGloss: e.target.checked })}
                />
                LLM-assisted gloss mapping
              </label>
            </div>

            <textarea
              rows={4}
              maxLength={500}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={
                lang === "ta"
                  ? "தமிழ் உரையை உள்ளிடவும் அல்லது மைக்ரோஃபோன் மூலம் பதிவு செய்யவும்…"
                  : "Speak into the microphone or type English text here (e.g. hello thank you water)…"
              }
              aria-label="Transcribed or typed text input"
              className="w-full rounded-md border border-white/[0.12] bg-[#080B10] p-3 text-sm leading-relaxed text-[#F4F7FB] placeholder:text-[#8A97A8]/60"
            />

            <div className="flex items-center justify-between gap-2">
              <Button
                size="sm"
                variant="ghost"
                disabled={!text}
                onClick={() => {
                  setText("");
                  setResult(null);
                  setPlaying(false);
                }}
              >
                Clear
              </Button>
              <Button
                variant="primary"
                disabled={!text.trim() || translating}
                onClick={() => void convert()}
              >
                {translating ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <ArrowRight className="h-4 w-4" />
                )}
                Translate to Sign Glosses
              </Button>
            </div>
          </Panel>
        </div>

        {/* Right Column: Sign Playback Stage + Gloss Sequence Strip */}
        <div className="space-y-4 xl:col-span-7">
          <Panel tactical className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
              <div>
                <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
                  Sign Asset Player
                </h2>
                <p className="text-xs text-[#8A97A8]">
                  {result
                    ? `Method: ${result.method} · ${result.latency_ms.toFixed(0)} ms · ${items.length} playback step(s)`
                    : "Translate speech or text to generate a playback sequence"}
                </p>
              </div>
              {currentItem && (
                <StatusBadge
                  label={currentItem.kind}
                  tone={
                    currentItem.kind === "sign"
                      ? "mint"
                      : currentItem.kind === "fingerspell_letter"
                        ? "accent"
                        : "warning"
                  }
                />
              )}
            </div>

            {/* Large Sign Stage */}
            {!result ? (
              <EmptyState
                icon={Play}
                title="No Playback Sequence Loaded"
                description="Record a voice clip or type a phrase on the left, then click Translate to Sign Glosses."
              />
            ) : (
              <>
                <div className="relative flex min-h-[320px] flex-col items-center justify-center overflow-hidden rounded-md border border-white/[0.1] bg-[#080B10] bg-telemetry-grid p-6">
                  {currentItem ? (
                    currentItem.kind === "sign" || currentItem.kind === "fingerspell_letter" ? (
                      <div className="flex w-full flex-col items-center gap-3">
                        {currentItem.asset_type === "video" && currentItem.asset_url ? (
                          <video
                            key={`${currentItem.index}-${currentItem.asset_url}`}
                            src={mediaUrl(currentItem.asset_url)}
                            autoPlay
                            muted
                            loop
                            playsInline
                            onLoadedMetadata={(e) => {
                              (e.target as HTMLVideoElement).playbackRate = speed;
                            }}
                            className="max-h-64 rounded border border-white/[0.12] bg-black"
                          />
                        ) : currentItem.asset_url ? (
                          <img
                            src={mediaUrl(currentItem.asset_url)}
                            alt={`Sign for ${currentItem.label}`}
                            className="max-h-64 rounded border border-white/[0.12] bg-black object-contain"
                          />
                        ) : null}

                        <div className="text-center space-y-1">
                          <p className="font-mono text-lg font-bold text-[#F4F7FB]">
                            {currentItem.label}
                          </p>
                          <p className="text-xs text-[#8A97A8]">
                            Source text: &ldquo;{currentItem.source_text}&rdquo;
                          </p>
                          {currentItem.notice && (
                            <p className="text-xs text-[#7BB1FF]">{currentItem.notice}</p>
                          )}
                        </div>
                      </div>
                    ) : (
                      /* Explicit text_fallback card — NEVER disguised as a sign video */
                      <div className="max-w-md rounded-lg border border-dashed border-[#F6C76A]/50 bg-[#F6C76A]/[0.06] px-6 py-8 text-center space-y-3">
                        <div className="inline-flex items-center gap-1.5 rounded border border-[#F6C76A]/40 bg-[#F6C76A]/10 px-2.5 py-1 font-mono text-[11px] uppercase tracking-wider text-[#F6C76A]">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          Text Fallback · Not a Sign Video
                        </div>
                        <p className="font-display text-3xl font-bold tracking-tight text-[#F4F7FB]">
                          {currentItem.label}
                        </p>
                        <p className="text-xs leading-relaxed text-[#FCE4B3]">
                          {currentItem.notice ||
                            "No validated sign asset exists for this token. Displaying labelled text instead."}
                        </p>
                      </div>
                    )
                  ) : (
                    <p className="text-sm text-[#8A97A8]">No playable items returned.</p>
                  )}
                </div>

                {/* Attribution & License Metadata */}
                {currentItem && (currentItem.attribution || currentItem.license) && (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-white/[0.08] bg-[#080B10] px-3 py-2 font-mono text-[11px] text-[#8A97A8]">
                    <span>Attribution: {currentItem.attribution || "—"}</span>
                    <span>License: {currentItem.license || "—"}</span>
                  </div>
                )}

                {/* Playback Transport Controls */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-3">
                  <div className="flex items-center gap-1.5">
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={idx <= 0}
                      onClick={() => {
                        setPlaying(false);
                        setIdx((p) => Math.max(0, p - 1));
                      }}
                      aria-label="Previous sign"
                    >
                      <SkipBack className="h-3.5 w-3.5" />
                      Prev
                    </Button>
                    <Button
                      size="sm"
                      variant="primary"
                      disabled={items.length === 0}
                      onClick={() => setPlaying((p) => !p)}
                    >
                      {playing ? (
                        <>
                          <Pause className="h-3.5 w-3.5" /> Pause
                        </>
                      ) : (
                        <>
                          <Play className="h-3.5 w-3.5" /> Play
                        </>
                      )}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={items.length === 0}
                      onClick={() => {
                        setIdx(0);
                        setPlaying(true);
                      }}
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Replay
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={idx >= items.length - 1}
                      onClick={() => {
                        setPlaying(false);
                        setIdx((p) => Math.min(items.length - 1, p + 1));
                      }}
                      aria-label="Next sign"
                    >
                      Next
                      <SkipForward className="h-3.5 w-3.5" />
                    </Button>
                  </div>

                  <div className="flex items-center gap-3">
                    <label className="flex items-center gap-1.5 font-mono text-xs text-[#8A97A8]">
                      Speed
                      <select
                        aria-label="Playback speed"
                        value={speed}
                        onChange={(e) => setSpeed(Number(e.target.value))}
                        className="rounded border border-white/[0.12] bg-[#080B10] px-2 py-1 text-xs text-[#F4F7FB]"
                      >
                        {[0.5, 0.75, 1, 1.25, 1.5].map((s) => (
                          <option key={s} value={s}>
                            {s}×
                          </option>
                        ))}
                      </select>
                    </label>
                    <span className="font-mono text-xs tabular-nums text-[#F4F7FB]">
                      {items.length ? idx + 1 : 0} / {items.length}
                    </span>
                  </div>
                </div>
              </>
            )}
          </Panel>

          {/* Translated Gloss Tokens & Vocabulary Honesty */}
          {result && (
            <Panel className="p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-sm font-semibold text-[#F4F7FB]">
                  Translated Gloss Tokens
                </h3>
                <span className="font-mono text-xs text-[#8A97A8]">
                  Sequence: {result.gloss_sequence.join(" ") || "—"}
                </span>
              </div>

              <div className="flex flex-wrap gap-2">
                {result.tokens.map((tok, i) => {
                  const isActive =
                    (tok.gloss && activeGlossOrText === tok.gloss) ||
                    (!tok.gloss && activeGlossOrText === tok.source_text);
                  const targetIdx = items.findIndex(
                    (it) =>
                      (tok.gloss && it.gloss === tok.gloss) ||
                      (!tok.gloss && it.source_text === tok.source_text),
                  );
                  return (
                    <button
                      key={`${tok.source_text}-${i}`}
                      type="button"
                      aria-current={isActive ? "step" : undefined}
                      onClick={() => {
                        if (targetIdx >= 0) {
                          setPlaying(false);
                          setIdx(targetIdx);
                        }
                      }}
                      className={`flex flex-col items-start rounded-md border px-3 py-2 text-left transition-colors ${
                        isActive
                          ? "border-[#438CFF] bg-[#438CFF]/15"
                          : tok.kind === "text_fallback"
                            ? "border-[#F6C76A]/35 bg-[#F6C76A]/[0.06]"
                            : "border-white/[0.1] bg-[#080B10] hover:border-white/25"
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-xs font-bold text-[#F4F7FB]">
                          {tok.gloss ?? tok.source_text}
                        </span>
                        {tok.has_validated_asset ? (
                          <CheckCircle2 className="h-3 w-3 text-[#63E6BE]" />
                        ) : (
                          <AlertTriangle className="h-3 w-3 text-[#F6C76A]" />
                        )}
                      </div>
                      <span className="mt-0.5 font-mono text-[10px] text-[#8A97A8]">
                        &ldquo;{tok.source_text}&rdquo; · {tok.kind}
                        {tok.matched_by ? ` (${tok.matched_by})` : ""}
                      </span>
                    </button>
                  );
                })}
              </div>

              {result.unsupported_words.length > 0 && (
                <div className="rounded border border-[#F6C76A]/35 bg-[#F6C76A]/10 px-3 py-2 text-xs text-[#FCE4B3]">
                  <strong className="font-mono">UNSUPPORTED VOCABULARY:</strong>{" "}
                  {result.unsupported_words.join(", ")} (not in validated ISL vocabulary;
                  shown as text fallback or fingerspelled if letter assets exist).
                </div>
              )}
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
