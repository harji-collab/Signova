import { useEffect, useState } from "react";
import { api } from "./lib/api";
import SignToVoice from "./pages/SignToVoice";
import Status from "./pages/Status";
import TrainingStudio from "./pages/TrainingStudio";
import VoiceToSign from "./pages/VoiceToSign";

const PAGES = { sign: "Sign → Voice", voice: "Voice → Sign", studio: "Training Studio", status: "System & Privacy" } as const;
type Page = keyof typeof PAGES;

export default function App() {
  const [page, setPage] = useState<Page>("status");
  const [backend, setBackend] = useState<"checking" | "up" | "down">("checking");
  useEffect(() => { api.health().then(() => setBackend("up")).catch(() => setBackend("down")); }, []);

  return (
    <div className="p-4 space-y-4">
      <header className="flex flex-wrap items-center gap-3">
        <h1 className="text-xl font-bold">SIGNOVA</h1>
        {(Object.keys(PAGES) as Page[]).map((p) => (
          <button key={p} className={`btn ${page === p ? "bg-slate-200" : ""}`} onClick={() => setPage(p)}>{PAGES[p]}</button>
        ))}
        <span className="text-xs">backend: {backend}</span>
      </header>
      {backend === "down" && <p className="text-red-700">Backend not reachable. Start it with scripts\run_backend.ps1.</p>}
      {/* Each page unmounts on navigation, which releases its camera / microphone. */}
      {page === "sign" && <SignToVoice />}
      {page === "voice" && <VoiceToSign />}
      {page === "studio" && <TrainingStudio />}
      {page === "status" && <Status />}
    </div>
  );
}
