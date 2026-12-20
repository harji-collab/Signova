import { useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { EvaluationMetrics } from "../lib/types";
import { AlertBanner } from "./ui";

const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const short = (label: string) => label.replace(/^(FS_|NUM_)/, "");

function Tile({ label, value, tone = "text-[#F4F7FB]" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded border border-white/[0.08] bg-[#080B10] p-2.5">
      <span className="font-mono text-[10px] uppercase text-[#8A97A8]">{label}</span>
      <p className={`mt-0.5 font-mono text-base font-semibold ${tone}`}>{value}</p>
    </div>
  );
}

/** Rejection and generalisation checks that the headline test accuracy does not show. */
function RobustnessNotes({ ev }: { ev: EvaluationMetrics }) {
  const partial = ev.incomplete_two_hand_detections;
  const mirrored = ev.robustness?.mirrored;
  const mir = typeof mirrored === "object" ? mirrored : null;
  const ext = ev.external_domain_shift;
  const rec = ev.recorded_signers;
  const rows: { label: string; value: string; bad?: boolean }[] = [];
  if (partial && partial.samples > 0)
    rows.push({
      label: `One hand of a two-handed sign (${partial.samples} real images)`,
      value: `wrong & accepted ${pct(partial.wrong_and_accepted_rate)}`,
      bad: (partial.wrong_and_accepted_rate ?? 0) > 0.02,
    });
  if (mir)
    rows.push({
      label: "Mirrored hands (other hand / mirrored camera)",
      value: `accuracy ${pct(mir.accuracy)} · gate accepts ${pct(mir.gate_accepts)}`,
      bad: (mir.gate_accepts ?? 1) < 0.8,
    });
  if (ext && ext.images > 0)
    rows.push({
      label: `Other-source images (${ext.subset ?? "external"}, ${ext.hands_detected ?? 0}/${ext.images} with hands)`,
      value: `accuracy ${pct(ext.accuracy_on_detected)} · wrong & accepted ${pct(ext.live_decision_rule?.wrong_and_accepted_rate)}`,
      bad: (ext.accuracy_on_detected ?? 0) < 0.5,
    });
  rows.push(
    rec && rec.sign_samples > 0 && rec.overall
      ? { label: `Recorded signers (${rec.sign_samples} samples)`, value: `accuracy ${pct(rec.overall.top1_accuracy)}` }
      : { label: "Recorded signers (new person, webcam)", value: "not measured", bad: true },
  );
  return (
    <div className="space-y-1 rounded border border-white/[0.08] bg-[#080B10] p-2">
      <span className="font-mono text-[10px] uppercase text-[#8A97A8]">Rejection & generalisation checks</span>
      {rows.map((r) => (
        <div key={r.label} className="flex flex-wrap justify-between gap-2 font-mono text-[11px]">
          <span className="text-[#8A97A8]">{r.label}</span>
          <span className={r.bad ? "text-[#FFB86B]" : "text-[#C9D3DF]"}>{r.value}</span>
        </div>
      ))}
      {(ext?.possible_convention_conflicts ?? []).map((f) => (
        <p key={f.external_class} className="font-mono text-[11px] text-[#FFB86B]">
          Other-source {short(f.external_class)} looks like trained {short(f.predicted_as)} ({pct(f.share)}): probably a
          different sign convention, not a model error.
        </p>
      ))}
    </div>
  );
}

/** Held-out test metrics of one trained model: accuracy, macro precision / recall / F1,
 *  unknown-sign rejection, per-class scores and the confusion matrix (from evaluation.json). */
export function EvaluationReport({ modelId }: { modelId: string }) {
  const [ev, setEv] = useState<EvaluationMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setEv(null);
    setError(null);
    api
      .evaluation({ model_id: modelId })
      .then((r) => alive && setEv(r))
      .catch((e) => alive && setError((e as ApiError).message));
    return () => {
      alive = false;
    };
  }, [modelId]);

  if (error) return <AlertBanner tone="warning" title="Evaluation unavailable" message={error} />;
  if (!ev) return <p className="font-mono text-xs text-[#8A97A8]">Loading test-set evaluation…</p>;

  const m = ev.metrics;
  const live = ev.live_decision_rule?.with_ood_gate;
  const cm = ev.confusion_matrix;
  return (
    <div className="space-y-3 rounded-md border border-white/[0.08] bg-[#0C1118] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">
          Held-out test evaluation · {m.test_samples ?? "—"} images
        </span>
        <span className="font-mono text-[11px] text-[#8A97A8]">
          {String(ev.split.strategy ?? "")} ·{" "}
          {ev.split.signer_independent ? "signer-independent" : "not signer-independent"}
        </span>
      </div>
      <div className="grid gap-2 sm:grid-cols-4">
        <Tile label="Accuracy" value={pct(m.accuracy)} tone="text-[#63E6BE]" />
        <Tile label="Macro precision" value={pct(m.macro_precision)} />
        <Tile label="Macro recall" value={pct(m.macro_recall)} />
        <Tile label="Macro F1" value={pct(m.macro_f1)} tone="text-[#63E6BE]" />
      </div>
      {live && (
        <div className="grid gap-2 sm:grid-cols-4">
          <Tile label="Live: accepted" value={pct(live.accepted_rate)} />
          <Tile label="Accepted precision" value={pct(live.accepted_precision)} />
          <Tile label="Rejected (unknown)" value={pct(live.rejected_rate)} />
          <Tile
            label="Wrong & accepted"
            value={pct(live.wrong_and_accepted_rate)}
            tone={live.wrong_and_accepted_rate ? "text-[#FF9DA6]" : "text-[#63E6BE]"}
          />
        </div>
      )}
      {m.end_to_end_accuracy != null && (
        <p className="font-mono text-[11px] text-[#8A97A8]">
          End-to-end accuracy incl. images where no hand was detected: {pct(m.end_to_end_accuracy)} · temperature{" "}
          {m.temperature ?? "—"} · ECE {m.ece_calibrated ?? "—"}
        </p>
      )}
      <RobustnessNotes ev={ev} />

      <div className="grid gap-3 xl:grid-cols-2">
        <div className="max-h-80 overflow-auto rounded border border-white/[0.08] bg-[#080B10] p-2">
          <p className="mb-1 font-mono text-[10px] uppercase text-[#8A97A8]">Confusion matrix (true ↓ / predicted →)</p>
          <table className="border-collapse font-mono text-[10px]">
            <thead>
              <tr>
                <th />
                {cm.labels.map((l) => (
                  <th key={l} className="px-1 text-center text-[#8A97A8]" title={l}>
                    {short(l)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {cm.matrix.map((row, r) => {
                const total = Math.max(1, row.reduce((a, b) => a + b, 0));
                return (
                  <tr key={cm.labels[r]}>
                    <td className="pr-1 text-right text-[#F4F7FB]" title={cm.labels[r]}>
                      {short(cm.labels[r])}
                    </td>
                    {row.map((v, c) => {
                      const ratio = v / total;
                      const bg =
                        v === 0
                          ? "bg-[#10151D] text-[#3A4557]"
                          : r === c
                            ? ratio > 0.7
                              ? "bg-[#63E6BE]/35 text-[#F4F7FB]"
                              : "bg-[#438CFF]/30 text-[#F4F7FB]"
                            : "bg-[#FF626E]/30 text-[#FFD0D4]";
                      return (
                        <td
                          key={c}
                          className={`border border-white/[0.05] px-1 py-0.5 text-center tabular-nums ${bg}`}
                          title={`${cm.labels[r]} → ${cm.labels[c]}: ${v}`}
                        >
                          {v}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="max-h-80 overflow-auto rounded border border-white/[0.08] bg-[#080B10] p-2">
          <table className="w-full text-left font-mono text-[11px]">
            <thead className="sticky top-0 bg-[#080B10] text-[#8A97A8]">
              <tr>
                <th className="py-1">Sign</th>
                <th className="py-1">Prec</th>
                <th className="py-1">Rec</th>
                <th className="py-1">F1</th>
                <th className="py-1 text-right">n</th>
              </tr>
            </thead>
            <tbody>
              {ev.per_class.map((c) => (
                <tr key={c.label} className="border-t border-white/[0.04]">
                  <td className="py-0.5 text-[#F4F7FB]">{c.label}</td>
                  <td className="py-0.5 text-[#8A97A8]">{c.support ? pct(c.precision) : "—"}</td>
                  <td className="py-0.5 text-[#8A97A8]">{c.support ? pct(c.recall) : "—"}</td>
                  <td className={`py-0.5 ${c.f1 < 0.9 && c.support ? "text-[#F6C76A]" : "text-[#63E6BE]"}`}>
                    {c.support ? pct(c.f1) : "not tested"}
                  </td>
                  <td className="py-0.5 text-right text-[#8A97A8]">{c.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      {ev.warnings.length > 0 && (
        <ul className="space-y-1 text-[11px] text-[#FCE4B3]">
          {ev.warnings.map((w) => (
            <li key={w}>• {w}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
