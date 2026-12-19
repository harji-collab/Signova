import { useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { PrivacySummary, SystemStatusResponse } from "../lib/types";

export default function Status() {
  const [status, setStatus] = useState<SystemStatusResponse | null>(null);
  const [privacy, setPrivacy] = useState<PrivacySummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => Promise.all([api.systemStatus(), api.privacySummary()])
    .then(([s, p]) => { setStatus(s); setPrivacy(p); setError(null); })
    .catch((e: ApiError) => setError(e.message));
  useEffect(() => { load(); }, []);

  return (
    <div className="space-y-4 max-w-4xl text-sm">
      {error && <p className="text-red-700">{error}</p>}
      {status && <>
        <p>SIGNOVA {status.version} · {status.hardware.platform} · Python {status.hardware.python} ·
          CUDA {status.hardware.cuda_available ? status.hardware.cuda_device : "not available (CPU mode)"}</p>
        <div className="grid gap-2 md:grid-cols-2">
          {Object.entries(status.components).map(([k, c]) => (
            <div key={k} className="border rounded p-2">
              <p><b>{c.name}</b>: <span className={c.state === "ready" ? "text-green-700" : "text-amber-700"}>{c.state}</span></p>
              <p className="text-xs">{c.detail}</p>
              {c.setup_steps.length > 0 && <ol className="list-decimal ml-4 text-xs">{c.setup_steps.map((s) => <li key={s}>{s}</li>)}</ol>}
            </div>))}
        </div>
        <div><b>Limitations</b><ul className="list-disc ml-4">{status.limitations.map((l) => <li key={l}>{l}</li>)}</ul></div>
      </>}
      {privacy && <div className="border rounded p-2">
        <p><b>Privacy</b>: camera frames stored: no · audio stored: no</p>
        <pre className="text-xs">{JSON.stringify(privacy.counts, null, 1)}</pre>
        <button className="btn" onClick={async () => {
          if (!confirm("Permanently delete ALL local SIGNOVA data (samples, feedback, profiles, models)?")) return;
          await api.deleteData("all"); load();
        }}>Delete all my data</button>
      </div>}
    </div>
  );
}
