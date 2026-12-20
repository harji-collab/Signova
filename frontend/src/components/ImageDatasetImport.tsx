import { useEffect, useState } from "react";
import { FolderInput, Images, Loader2, Square, Trash2 } from "lucide-react";
import { api, ApiError } from "../lib/api";
import type { ImageClass, ImageDataset, RejectedImagesResponse } from "../lib/types";
import { AlertBanner, Button, Panel, StatusBadge } from "./ui";

const inputCls =
  "w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]";

const CATEGORY_LABEL: Record<string, string> = {
  no_hand: "No hand detected",
  incomplete: "1 of 2 hands",
  extraction_error: "Extraction error",
  invalid_image: "Invalid image",
  too_small: "Too small",
  duplicate: "Duplicate",
  label_conflict: "Label conflict",
  not_image: "Not an image",
  too_deep: "Folder too deep",
};

const pct = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

function statusTone(s: ImageDataset["status"]) {
  return s === "succeeded" ? "mint" : s === "running" ? "accent" : s === "cancelled" ? "neutral" : "danger";
}

function ClassTable({ classes }: { classes: ImageClass[] }) {
  return (
    <div className="max-h-72 overflow-auto rounded border border-white/[0.08]">
      <table className="w-full text-left font-mono text-[11px]">
        <thead className="sticky top-0 bg-[#10151D] text-[#8A97A8]">
          <tr>
            <th className="px-2 py-1.5">Folder</th>
            <th className="px-2 py-1.5">Sign</th>
            <th className="px-2 py-1.5">Dictionary</th>
            <th className="px-2 py-1.5 text-right">Images</th>
            <th className="px-2 py-1.5 text-right">No hand</th>
            <th className="px-2 py-1.5 text-right">1 of 2</th>
            <th className="px-2 py-1.5 text-right">Train / Val / Test</th>
          </tr>
        </thead>
        <tbody>
          {classes.map((c) => (
            <tr key={c.folder} className="border-t border-white/[0.04]" title={c.reason || undefined}>
              <td className="px-2 py-1 text-[#F4F7FB]">{c.folder}</td>
              <td className="px-2 py-1 text-[#F4F7FB]">
                {c.gloss ?? <span className="text-[#FF9DA6]">unmapped</span>}
                {c.hands === "two" && <span className="ml-1 text-[#8A97A8]">(2 hands)</span>}
              </td>
              <td className="px-2 py-1">
                {c.gloss == null ? (
                  <span className="text-[#FF9DA6]">{c.reason.slice(0, 48)}</span>
                ) : c.usable ? (
                  <span className="text-[#63E6BE]">validated</span>
                ) : (
                  <span className="text-[#F6C76A]">needs validation</span>
                )}
              </td>
              <td className="px-2 py-1 text-right text-[#8A97A8]">{c.accepted_images ?? c.images}</td>
              <td className="px-2 py-1 text-right text-[#8A97A8]">{c.no_hand ?? "—"}</td>
              <td className="px-2 py-1 text-right text-[#8A97A8]">{c.incomplete ?? "—"}</td>
              <td className="px-2 py-1 text-right text-[#8A97A8]">
                {c.split?.train != null ? `${c.split.train} / ${c.split.val} / ${c.split.test}` : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RejectedList({ datasetId }: { datasetId: string }) {
  const [category, setCategory] = useState("");
  const [data, setData] = useState<RejectedImagesResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .imageDatasetRejected(datasetId, { category: category || undefined, limit: 200 })
      .then((r) => alive && setData(r))
      .catch((e) => alive && setError((e as ApiError).message));
    return () => {
      alive = false;
    };
  }, [datasetId, category]);

  if (error) return <AlertBanner tone="danger" message={error} />;
  if (!data) return <p className="font-mono text-xs text-[#8A97A8]">Loading rejected images…</p>;
  if (Object.keys(data.by_category).length === 0) {
    return <p className="font-mono text-xs text-[#63E6BE]">No rejected images or failed detections.</p>;
  }
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1.5">
        <button
          type="button"
          onClick={() => setCategory("")}
          className={`rounded border px-2 py-0.5 font-mono text-[11px] ${category === "" ? "border-[#438CFF] text-[#F4F7FB]" : "border-white/[0.12] text-[#8A97A8]"}`}
        >
          all
        </button>
        {Object.entries(data.by_category).map(([cat, n]) => (
          <button
            key={cat}
            type="button"
            onClick={() => setCategory(cat)}
            className={`rounded border px-2 py-0.5 font-mono text-[11px] ${category === cat ? "border-[#438CFF] text-[#F4F7FB]" : "border-white/[0.12] text-[#8A97A8]"}`}
          >
            {CATEGORY_LABEL[cat] ?? cat}: {n}
          </button>
        ))}
      </div>
      <div className="max-h-56 overflow-auto rounded border border-white/[0.08]">
        <table className="w-full text-left font-mono text-[11px]">
          <tbody>
            {data.items.map((r) => (
              <tr key={r.path + r.category} className="border-t border-white/[0.04]">
                <td className="px-2 py-1 text-[#F4F7FB]">{r.path}</td>
                <td className={`px-2 py-1 ${r.severity === "rejected" ? "text-[#FF9DA6]" : "text-[#F6C76A]"}`}>
                  {r.severity}
                </td>
                <td className="px-2 py-1 text-[#8A97A8]">{r.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="font-mono text-[10px] text-[#8A97A8]">
        Showing {data.items.length} of {data.total}. Rejected files are never used; flagged images (no hand / one of
        two hands) are excluded from training but still count as errors in end-to-end test accuracy.
      </p>
    </div>
  );
}

function DatasetCard({
  d,
  selected,
  onUse,
  onChanged,
}: {
  d: ImageDataset;
  selected: boolean;
  onUse: (id: string) => void;
  onChanged: () => void | Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const t = d.totals;
  const lc = d.split?.leakage_check;

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setErr(null);
    try {
      await fn();
      await onChanged();
    } catch (e) {
      setErr((e as ApiError).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className={`space-y-2 rounded border bg-[#080B10] p-3 text-xs ${selected ? "border-[#438CFF]/60" : "border-white/[0.08]"}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <StatusBadge label={d.status} tone={statusTone(d.status)} pulse={d.status === "running"} />
          <span className="truncate font-medium text-[#F4F7FB]" title={d.root}>
            {d.name}
          </span>
          <span className="font-mono text-[11px] text-[#8A97A8]">{d.id}</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {d.status === "succeeded" && (
            <Button size="sm" variant={selected ? "mint" : "secondary"} onClick={() => onUse(d.id)}>
              {selected ? "Selected for training" : "Use for training"}
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => setOpen((o) => !o)}>
            {open ? "Hide report" : "Report"}
          </Button>
          {d.status === "running" ? (
            <Button size="sm" variant="danger" disabled={busy} onClick={() => run(() => api.cancelImageImport(d.id))}>
              <Square className="h-3 w-3" /> Cancel
            </Button>
          ) : (
            <Button
              size="sm"
              variant="ghost"
              disabled={busy}
              title="Delete derived landmarks and report (source images are not touched)"
              onClick={() => {
                if (window.confirm(`Delete the imported landmarks of "${d.name}"? Source images are not touched.`)) {
                  void run(() => api.deleteImageDataset(d.id));
                }
              }}
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          )}
        </div>
      </div>

      {d.status === "running" && (
        <div className="space-y-1">
          <div className="h-1.5 overflow-hidden rounded bg-white/[0.06]">
            <div className="h-full bg-[#438CFF] transition-all" style={{ width: `${d.progress.percent ?? 2}%` }} />
          </div>
          <p className="font-mono text-[11px] text-[#8A97A8]">
            {d.progress.phase} · {d.progress.done}/{d.progress.total} · {d.progress.message}
          </p>
        </div>
      )}
      {d.error && <AlertBanner tone="danger" message={d.error} />}
      {err && <AlertBanner tone="danger" message={err} />}

      {d.status === "succeeded" && (
        <div className="grid gap-2 font-mono text-[11px] sm:grid-cols-4">
          <span className="text-[#8A97A8]">
            images <span className="text-[#F4F7FB]">{t.accepted_images}</span>
          </span>
          <span className="text-[#8A97A8]">
            usable <span className="text-[#63E6BE]">{t.usable_for_training}</span>
          </span>
          <span className="text-[#8A97A8]">
            no hand <span className="text-[#F6C76A]">{t.no_hand_detected}</span> · 1/2{" "}
            <span className="text-[#F6C76A]">{t.incomplete_detections}</span>
          </span>
          <span className="text-[#8A97A8]">
            rejected <span className="text-[#FF9DA6]">{(t.invalid_images ?? 0) + (t.label_conflicts ?? 0)}</span> · dup{" "}
            {t.duplicates_removed}
          </span>
        </div>
      )}
      {d.status === "succeeded" && !d.readiness.ready && (
        <ul className="space-y-0.5 rounded border border-[#F6C76A]/35 bg-[#F6C76A]/10 p-2 text-[11px] text-[#FCE4B3]">
          {d.readiness.reasons.slice(0, 6).map((r) => (
            <li key={r}>• {r}</li>
          ))}
        </ul>
      )}

      {open && (
        <div className="space-y-3 border-t border-white/[0.08] pt-3">
          {d.split?.strategy && (
            <div className="space-y-1 font-mono text-[11px] text-[#8A97A8]">
              <p>
                Split: <span className="text-[#F4F7FB]">{d.split.strategy}</span> ·{" "}
                {d.split.signer_independent ? (
                  <span className="text-[#63E6BE]">signer-independent</span>
                ) : (
                  <span className="text-[#F6C76A]">NOT signer-independent</span>
                )}{" "}
                · train {d.split.counts?.train} / val {d.split.counts?.val} / test {d.split.counts?.test}
                {d.split.counts?.external ? ` / external ${d.split.counts.external}` : ""}
              </p>
              {lc?.test_near_duplicate_of_train_fraction != null && (
                <p title={lc.definition}>
                  Leakage check: {pct(lc.test_near_duplicate_of_train_fraction)} of test images near-identical to a
                  training image (random split: {pct(lc.random_split_baseline_fraction)})
                </p>
              )}
            </div>
          )}
          {d.warnings.length > 0 && (
            <ul className="space-y-1 text-[11px] text-[#FCE4B3]">
              {d.warnings.map((w) => (
                <li key={w}>• {w}</li>
              ))}
            </ul>
          )}
          <ClassTable classes={d.classes} />
          {d.status === "succeeded" && <RejectedList datasetId={d.id} />}
          {d.log_tail.length > 0 && d.status !== "succeeded" && (
            <pre className="max-h-32 overflow-auto font-mono text-[11px] text-[#8A97A8]">{d.log_tail.join("\n")}</pre>
          )}
        </div>
      )}
    </div>
  );
}

export function ImageDatasetImport({
  datasets,
  selectedId,
  onUseForTraining,
  onChanged,
}: {
  datasets: ImageDataset[];
  selectedId: string;
  onUseForTraining: (id: string) => void;
  onChanged: () => void | Promise<void>;
}) {
  const [rootPath, setRootPath] = useState("");
  const [name, setName] = useState("");
  const [addMissing, setAddMissing] = useState(false);
  const [minDetection, setMinDetection] = useState(0.3);
  const [split, setSplit] = useState<"auto" | "signer" | "sequence" | "group">("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ message: string; classes?: ImageClass[] } | null>(null);
  const running = datasets.some((d) => d.status === "running");

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => void onChanged(), 1500);
    return () => window.clearInterval(id);
  }, [running, onChanged]);

  const startImport = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.importImageDataset({
        root_path: rootPath.trim(),
        name: name.trim() || undefined,
        add_missing_signs: addMissing,
        min_detection_confidence: minDetection,
        split_strategy: split,
      });
      await onChanged();
    } catch (e) {
      const err = e as ApiError;
      const details = err.details as { classes?: ImageClass[] } | undefined;
      setError({ message: err.message, classes: details?.classes });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel className="p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
        <div className="flex items-center gap-2">
          <Images className="h-4 w-4 text-[#438CFF]" />
          <h2 className="font-display text-base font-semibold text-[#F4F7FB]">Bulk Image Dataset Import</h2>
        </div>
        <span className="font-mono text-[11px] text-[#8A97A8]">
          MediaPipe hand landmarks · images are read in place, never copied
        </span>
      </div>

      <div className="grid gap-3 lg:grid-cols-12">
        <label className="space-y-1 text-xs lg:col-span-6">
          <span className="text-[#8A97A8]">Dataset folder on this computer (one sub-folder per sign)</span>
          <input
            value={rootPath}
            onChange={(e) => setRootPath(e.target.value)}
            placeholder="C:\Users\you\Downloads\isl dataset\Indian"
            className={`${inputCls} font-mono`}
          />
        </label>
        <label className="space-y-1 text-xs lg:col-span-2">
          <span className="text-[#8A97A8]">Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="optional" className={inputCls} />
        </label>
        <label className="space-y-1 text-xs lg:col-span-2">
          <span className="text-[#8A97A8]">Min detection conf.</span>
          <input
            type="number"
            step="0.05"
            min={0.05}
            max={0.95}
            value={minDetection}
            onChange={(e) => setMinDetection(Number(e.target.value))}
            className={`${inputCls} font-mono`}
          />
        </label>
        <label className="space-y-1 text-xs lg:col-span-2">
          <span className="text-[#8A97A8]">Split</span>
          <select
            value={split}
            onChange={(e) => setSplit(e.target.value as typeof split)}
            className={`${inputCls} font-mono`}
          >
            <option value="auto">auto</option>
            <option value="signer">signer hold-out</option>
            <option value="sequence">video-frame blocks</option>
            <option value="group">near-duplicate groups</option>
          </select>
        </label>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <label className="inline-flex items-center gap-2 text-xs text-[#F4F7FB]">
          <input type="checkbox" checked={addMissing} onChange={(e) => setAddMissing(e.target.checked)} />
          Add unknown folders to the Sign Dictionary as unvalidated entries
        </label>
        <Button variant="primary" disabled={busy || running || rootPath.trim().length < 3} onClick={() => void startImport()}>
          {busy || running ? <Loader2 className="h-4 w-4 animate-spin" /> : <FolderInput className="h-4 w-4" />}
          {running ? "Import running…" : "Import Dataset"}
        </Button>
      </div>
      <p className="text-[11px] leading-relaxed text-[#8A97A8]">
        Folders map to signs by name: letters → FS_A…, digits → NUM_1…, otherwise the gloss or English word in the
        Sign Dictionary (“_NONE” = non-sign class). Put each signer in a sub-folder (<span className="font-mono">sign/signer/img.jpg</span>)
        or add <span className="font-mono">signers.csv</span> (path,signer) for a signer-independent test split. Corrupt
        images and duplicates are rejected; images where no hand is detected are reported.
      </p>

      {error && (
        <div className="space-y-2">
          <AlertBanner tone="danger" title="Import rejected" message={error.message} />
          {error.classes && <ClassTable classes={error.classes} />}
        </div>
      )}

      {datasets.length > 0 ? (
        <div className="space-y-2">
          {datasets.map((d) => (
            <DatasetCard
              key={d.id}
              d={d}
              selected={d.id === selectedId}
              onUse={onUseForTraining}
              onChanged={onChanged}
            />
          ))}
        </div>
      ) : (
        <p className="font-mono text-xs text-[#8A97A8]">No image datasets imported yet.</p>
      )}
    </Panel>
  );
}
