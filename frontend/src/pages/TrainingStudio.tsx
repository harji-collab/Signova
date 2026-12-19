import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { DatasetStatistics, LandmarkFrame, ModelKind, ModelsResponse, Sample, TrainingStatusResponse, VocabularyResponse } from "../lib/types";
import { useLandmarkStream } from "../lib/useLandmarkStream";

const NONE = "_NONE";

export default function TrainingStudio() {
  const [vocab, setVocab] = useState<VocabularyResponse | null>(null);
  const [stats, setStats] = useState<DatasetStatistics | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [training, setTraining] = useState<TrainingStatusResponse | null>(null);
  const [label, setLabel] = useState("");
  const [kind, setKind] = useState<ModelKind>("static");
  const [signer, setSigner] = useState("s01");
  const [phase, setPhase] = useState<"idle" | "countdown" | "recording">("idle");
  const [msg, setMsg] = useState<string | null>(null);
  const frames = useRef<LandmarkFrame[]>([]);
  const recording = useRef(false);

  const refresh = useCallback(async () => {
    try {
      const [v, s, m, t] = await Promise.all([api.vocabulary(), api.datasetStatistics(), api.models(), api.trainingStatus()]);
      setVocab(v); setStats(s); setModels(m); setTraining(t);
      if (label) setSamples((await api.listSamples({ label, limit: 50 })).samples);
    } catch (e) { setMsg((e as ApiError).message); }
  }, [label]);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => { // poll while a job runs
    if (!training?.active) return;
    const t = window.setInterval(refresh, 2000);
    return () => window.clearInterval(t);
  }, [training?.active, refresh]);

  const stream = useLandmarkStream("training-studio", (f) => {
    if (recording.current && frames.current.length < 300) frames.current.push(f);
  }, 30);

  const record = async () => {
    if (!label) return setMsg("Select a sign first");
    setMsg(null); setPhase("countdown");
    await new Promise((r) => setTimeout(r, 3000));
    frames.current = []; recording.current = true; setPhase("recording");
    await new Promise((r) => setTimeout(r, kind === "static" ? 1000 : 2500));
    recording.current = false; setPhase("idle");
    const captured = frames.current;
    const withHands = captured.filter((f) => f.left_hand || f.right_hand).length;
    try {
      const s = await api.createSample({ label, kind, signer_id: signer, frames: captured });
      setMsg(`Saved ${s.n_frames} frames (${withHands} with hands).`);
      refresh();
    } catch (e) { setMsg(`Not saved: ${(e as ApiError).message}`); }
  };

  const usable = vocab?.entries.filter((e) => e.usable) ?? [];
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <section className="space-y-2">
        <video ref={stream.videoRef} className="w-full -scale-x-100 rounded bg-black" muted playsInline />
        <div className="flex flex-wrap gap-2 items-center">
          {stream.running ? <button className="btn" onClick={stream.stop}>Stop camera</button>
            : <button className="btn" onClick={stream.start} disabled={stream.loading}>{stream.loading ? "Loading…" : "Start camera"}</button>}
          <span className="text-sm">hands seen: {[stream.lastFrame?.left_hand && "left", stream.lastFrame?.right_hand && "right"].filter(Boolean).join(", ") || "none"}</span>
        </div>
        <p className="text-xs text-slate-500">Handedness check: raise only your RIGHT hand - the indicator must say "right".</p>
        {stream.error && <p className="text-red-700">{stream.error}</p>}
        <div className="flex flex-wrap gap-2 items-center">
          <select value={label} onChange={(e) => setLabel(e.target.value)}>
            <option value="">Select sign…</option>
            {usable.map((e) => <option key={e.gloss} value={e.gloss}>{e.gloss} ({e.sample_count})</option>)}
            <option value={NONE}>{NONE} (rest / non-sign)</option>
          </select>
          <select value={kind} onChange={(e) => setKind(e.target.value as ModelKind)}><option value="static">static</option><option value="dynamic">dynamic</option></select>
          <input className="border px-1 w-20" value={signer} onChange={(e) => setSigner(e.target.value)} title="signer id" />
          <button className="btn" onClick={record} disabled={!stream.running || phase !== "idle"}>
            {phase === "countdown" ? "Get ready…" : phase === "recording" ? "Recording…" : "Record sample"}</button>
        </div>
        {vocab && usable.length === 0 && <p className="text-amber-700 text-sm">No validated signs yet. Validate signs (POST /api/vocabulary/&lt;gloss&gt;/validation) before recording.</p>}
        {msg && <p className="text-sm">{msg}</p>}
        <ul className="text-xs max-h-48 overflow-auto">
          {samples.map((s) => <li key={s.id}>{s.kind} · {s.signer_id} · {s.n_frames}f · {s.created_at}
            <button className="ml-2 text-red-600" onClick={async () => { await api.deleteSample(s.id); refresh(); }}>delete</button></li>)}
        </ul>
      </section>

      <section className="space-y-3 text-sm">
        <h3 className="font-semibold">Class balance</h3>
        <table className="text-xs"><tbody>
          {stats && Object.entries(stats.labels).map(([g, s]) => <tr key={g}><td className="pr-2">{g}</td><td>static {s.static}</td><td className="pl-2">dynamic {s.dynamic}</td><td className="pl-2">signers {s.signers.length}</td></tr>)}
        </tbody></table>
        {stats?.warnings.map((w) => <p key={w} className="text-amber-700 text-xs">{w}</p>)}
        {(["static", "dynamic"] as const).map((k) => (
          <div key={k} className="border rounded p-2">
            <p><b>{k}</b>: {stats?.readiness[k].ready ? "ready to train" : "not ready"}</p>
            {stats?.readiness[k].reasons.map((r) => <p key={r} className="text-xs">{r}</p>)}
            <button className="btn mt-1" disabled={!stats?.readiness[k].ready || !!training?.active}
              onClick={async () => { try { await api.startTraining({ kind: k }); refresh(); } catch (e) { setMsg((e as ApiError).message); } }}>Train {k} model</button>
            <p className="text-xs">Deployed: {models?.[k].deployed?.id ?? models?.[k].state}</p>
          </div>))}
        {training?.active && <div className="border rounded p-2">
          <p>Training {training.active.id}: {training.active.progress.phase} {training.active.progress.epoch}/{training.active.progress.epochs}</p>
          <p className="text-xs">{training.active.progress.message}</p>
        </div>}
        <h3 className="font-semibold">Models</h3>
        <ul className="text-xs space-y-1">
          {models?.versions.map((m) => <li key={m.id}>{m.id} · {m.status} · acc {m.metrics.accuracy ?? "—"} · F1 {m.metrics.macro_f1 ?? "—"}
            {m.metrics.signer_independent === false && " (not signer-independent)"}
            {m.status === "candidate" && <button className="ml-2 btn" onClick={async () => { await api.deployModel(m.id); refresh(); }}>deploy</button>}</li>)}
        </ul>
        {training?.recent.filter((j) => j.status === "failed").slice(0, 1).map((j) => <p key={j.id} className="text-red-700 text-xs">Last failed job: {j.error}</p>)}
      </section>
    </div>
  );
}
