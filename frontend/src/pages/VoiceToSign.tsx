import { useEffect, useRef, useState } from "react";
import { api, ApiError, mediaUrl } from "../lib/api";
import { AudioRecorder } from "../lib/speech";
import type { LanguageCode, TextToGlossResponse } from "../lib/types";

export default function VoiceToSign() {
  const rec = useRef(new AudioRecorder());
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);
  const [lang, setLang] = useState<LanguageCode>("en");
  const [useLlm, setUseLlm] = useState(false);
  const [text, setText] = useState("");
  const [result, setResult] = useState<TextToGlossResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  useEffect(() => () => rec.current.cancel(), []); // release mic on page change

  const toggleRecord = async () => {
    setError(null);
    if (!recording) {
      try { await rec.current.start(); setRecording(true); } catch (e) { setError((e as Error).message); }
      return;
    }
    setRecording(false);
    setBusy(true);
    try {
      const blob = await rec.current.stop();
      const t = await api.transcribe(blob, lang);
      setText(t.text);
      if (t.warnings.length) setError(t.warnings.join("; "));
    } catch (e) { setError((e as ApiError).message); } finally { setBusy(false); }
  };

  const convert = async () => {
    setBusy(true); setError(null);
    try { const r = await api.textToGloss({ text, source_language: lang, use_llm: useLlm }); setResult(r); setIdx(0); setPlaying(true); }
    catch (e) { setError((e as ApiError).message); } finally { setBusy(false); }
  };

  const items = result?.playback.items ?? [];
  const item = items[idx];
  useEffect(() => { // auto-advance for timed playback
    if (!playing || !item) return;
    const t = window.setTimeout(() => {
      if (idx < items.length - 1) setIdx(idx + 1); else setPlaying(false);
    }, item.duration_ms / speed);
    return () => window.clearTimeout(t);
  }, [playing, idx, item, items.length, speed]);

  return (
    <div className="space-y-3 max-w-3xl">
      <div className="flex flex-wrap gap-2 items-center">
        <select value={lang} onChange={(e) => setLang(e.target.value as LanguageCode)}><option value="en">English</option><option value="ta">Tamil</option></select>
        <button className="btn" onClick={toggleRecord} disabled={busy}>{recording ? "Stop recording" : "Record speech"}</button>
        <label className="text-sm"><input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} /> LLM-assisted mapping</label>
      </div>
      <textarea className="w-full border rounded p-2" rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Transcribed or typed text" />
      <button className="btn" onClick={convert} disabled={busy || !text.trim()}>{busy ? "Working…" : "Convert to signs"}</button>
      {error && <p className="text-amber-700 text-sm">{error}</p>}

      {result && (
        <div className="space-y-2">
          <p className="text-sm">Glosses: {result.gloss_sequence.join(" ") || "—"} · method: {result.method}
            {result.unsupported_words.length > 0 && <> · not in vocabulary: {result.unsupported_words.join(", ")}</>}</p>
          {result.warnings.map((w) => <p key={w} className="text-xs text-amber-700">{w}</p>)}
          <div className="rounded border h-64 flex items-center justify-center bg-white">
            {item?.kind === "sign" || item?.kind === "fingerspell_letter" ? (
              item.asset_type === "video"
                ? <video key={item.asset_url!} src={mediaUrl(item.asset_url!)} autoPlay muted className="max-h-60"
                    onLoadedMetadata={(e) => { (e.target as HTMLVideoElement).playbackRate = speed; }} />
                : <img src={mediaUrl(item.asset_url!)} alt={item.label} className="max-h-60" />
            ) : item ? (
              <div className="text-center"><p className="text-3xl">{item.label}</p><p className="text-xs text-amber-700">{item.notice}</p></div>
            ) : <p>—</p>}
          </div>
          {item?.notice && item.kind !== "text_fallback" && <p className="text-xs">{item.notice}</p>}
          {item?.attribution && <p className="text-xs text-slate-500">{item.attribution} · {item.license}</p>}
          <div className="flex gap-2 items-center">
            <button className="btn" onClick={() => setIdx(Math.max(0, idx - 1))}>Prev</button>
            <button className="btn" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
            <button className="btn" onClick={() => { setIdx(0); setPlaying(true); }}>Replay</button>
            <button className="btn" onClick={() => setIdx(Math.min(items.length - 1, idx + 1))}>Next</button>
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
              {[0.5, 0.75, 1, 1.25, 1.5].map((s) => <option key={s} value={s}>{s}×</option>)}
            </select>
            <span className="text-sm">{items.length ? idx + 1 : 0}/{items.length}</span>
          </div>
        </div>)}
    </div>
  );
}
