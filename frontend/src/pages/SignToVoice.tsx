import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import { RecognitionSocket, type SocketState } from "../lib/recognitionSocket";
import { speak } from "../lib/speech";
import type { BufferSnapshot, Candidate, GlossToTextResponse, LanguageCode, Prediction, ServerMessage, TrackingStatus } from "../lib/types";
import { useLandmarkStream } from "../lib/useLandmarkStream";

export default function SignToVoice() {
  const sock = useRef<RecognitionSocket | null>(null);
  const [sockState, setSockState] = useState<SocketState>("closed");
  const [status, setStatus] = useState<TrackingStatus | null>(null);
  const [buffer, setBuffer] = useState<BufferSnapshot>({ tokens: [], text_preview: "", can_undo: false });
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [log, setLog] = useState<Prediction[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [lang, setLang] = useState<LanguageCode>("en");
  const [useLlm, setUseLlm] = useState(true);
  const [sentence, setSentence] = useState<GlossToTextResponse | null>(null);

  const onMessage = useCallback((m: ServerMessage) => {
    switch (m.type) {
      case "session": setBuffer(m.buffer); setCandidates(m.candidates); break;
      case "status": setStatus(m.status); break;
      case "buffer": setBuffer(m.buffer); setSentence(null); break;
      case "candidates": setCandidates(m.candidates); break;
      case "prediction":
        setLog((l) => [m.prediction, ...l].slice(0, 8));
        if (m.candidate) setCandidates((c) => [...c, m.candidate!].slice(-5));
        break;
      case "notice": case "error": setNotice(`${m.code}: ${m.message}`); break;
    }
  }, []);

  const stream = useLandmarkStream("sign-to-voice", (f) => sock.current?.sendFrame(f), 30);

  const startAll = async () => {
    sock.current?.close();
    sock.current = new RecognitionSocket({ onMessage, onState: (s, info) => { setSockState(s); if (info) setNotice(info); } });
    sock.current.connect();
    await stream.start();
  };
  const stopAll = () => { stream.stop(); sock.current?.close(); sock.current = null; };
  useEffect(() => () => sock.current?.close(), []);

  const makeSentence = async () => {
    try {
      const r = await api.glossToText({ glosses: buffer.tokens.map((t) => t.gloss), target_language: lang, use_llm: useLlm });
      setSentence(r);
    } catch (e) { setNotice((e as ApiError).message); }
  };

  return (
    <div className="grid gap-4 md:grid-cols-2">
      <section className="space-y-2">
        <video ref={stream.videoRef} className="w-full -scale-x-100 rounded bg-black" muted playsInline />
        <div className="flex gap-2">
          {stream.running
            ? <button className="btn" onClick={stopAll}>Stop</button>
            : <button className="btn" onClick={startAll} disabled={stream.loading}>{stream.loading ? "Loading…" : "Start camera"}</button>}
          <span className="text-sm">socket: {sockState}</span>
        </div>
        {stream.error && <p className="text-red-700">{stream.error}</p>}
        {notice && <p className="text-amber-700 text-sm">{notice}</p>}
        <p className="text-sm">Tracking: <b>{status?.state ?? "—"}</b> · hands: {status?.hands.join(", ") || "none"} ·
          fps {status?.fps ?? 0} · dropped {status?.frames_dropped ?? 0}</p>
        <ul className="text-xs space-y-1">
          {log.map((p, i) => <li key={i}>[{p.status}] {p.gloss ?? "—"} {p.confidence != null && `(${(p.confidence * 100).toFixed(0)}%)`} {p.reason}</li>)}
        </ul>
      </section>

      <section className="space-y-3">
        {candidates.map((c) => (
          <div key={c.id} className="rounded border border-amber-400 p-2">
            <p>Uncertain: is this <b>{c.gloss}</b>? ({(c.confidence * 100).toFixed(0)}%)</p>
            <div className="flex flex-wrap gap-1 mt-1">
              {c.alternatives.map((a) => (
                <button key={a.gloss} className="btn" onClick={() => sock.current?.send({ type: "confirm", candidate_id: c.id, gloss: a.gloss })}>
                  {a.gloss} {(a.probability * 100).toFixed(0)}%
                </button>))}
              <button className="btn" onClick={() => sock.current?.send({ type: "dismiss", candidate_id: c.id })}>None of these</button>
            </div>
          </div>))}

        <div className="rounded border p-2 min-h-16">
          <p className="text-xs text-slate-500">Confirmed signs</p>
          <div className="flex flex-wrap gap-1">
            {buffer.tokens.map((t) => (
              <span key={t.id} className="rounded bg-slate-200 px-2">{t.gloss}
                <button className="ml-1 text-red-600" title="remove" onClick={() => sock.current?.send({ type: "buffer", op: "delete", token_id: t.id })}>×</button>
              </span>))}
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn" disabled={!buffer.can_undo} onClick={() => sock.current?.send({ type: "buffer", op: "undo" })}>Undo</button>
          <button className="btn" onClick={() => sock.current?.send({ type: "buffer", op: "clear" })}>Clear</button>
          <select value={lang} onChange={(e) => setLang(e.target.value as LanguageCode)}><option value="en">English</option><option value="ta">Tamil</option></select>
          <label className="text-sm"><input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} /> LLM sentence</label>
          <button className="btn" disabled={!buffer.tokens.length} onClick={makeSentence}>Make sentence</button>
        </div>
        {sentence && (
          <div className="rounded border p-2 space-y-1">
            <p className="text-lg">{sentence.text}</p>
            <p className="text-xs">{sentence.is_inferred ? `Suggested by ${sentence.llm_model} (inferred wording)` : "Literal rendering of confirmed signs"} · literal: {sentence.literal_text}</p>
            {sentence.warnings.map((w) => <p key={w} className="text-xs text-amber-700">{w}</p>)}
            <div className="flex gap-2">
              <button className="btn" onClick={() => speak(sentence.text, lang)}>Speak</button>
              <button className="btn" onClick={() => speak(sentence.literal_text, lang)}>Speak literal</button>
            </div>
          </div>)}
      </section>
    </div>
  );
}
