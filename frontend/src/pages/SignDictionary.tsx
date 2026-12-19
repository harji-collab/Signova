import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Film,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Upload,
} from "lucide-react";
import {
  AlertBanner,
  Button,
  EmptyState,
  LoadingPanel,
  Modal,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError, mediaUrl } from "../lib/api";
import type { SignAsset, VocabularyEntry } from "../lib/types";

export default function SignDictionary() {
  const { vocabulary, refreshCore } = useApp();

  const [assets, setAssets] = useState<SignAsset[]>([]);
  const [fingerspelling, setFingerspelling] = useState(false);
  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState<{ tone: "info" | "mint" | "danger" | "warning"; text: string } | null>(null);

  // Filters
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<"all" | "validated" | "unvalidated" | "rejected">("all");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [assetFilter, setAssetFilter] = useState<"all" | "with_asset" | "no_asset">("all");

  // Detail & Validation modal
  const [selected, setSelected] = useState<VocabularyEntry | null>(null);
  const [valStatus, setValStatus] = useState<"validated" | "unvalidated" | "rejected">("validated");
  const [validatedBy, setValidatedBy] = useState("");
  const [reference, setReference] = useState("");
  const [motion, setMotion] = useState<"static" | "dynamic" | "">("");
  const [hands, setHands] = useState<"one" | "two" | "">("");
  const [notes, setNotes] = useState("");

  // Add sign modal
  const [showAddSign, setShowAddSign] = useState(false);
  const [newGloss, setNewGloss] = useState("");
  const [newEnglish, setNewEnglish] = useState("");
  const [newTamil, setNewTamil] = useState("");
  const [newCategory, setNewCategory] = useState("general");

  // Upload asset modal
  const [showUpload, setShowUpload] = useState(false);
  const [uploadGloss, setUploadGloss] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadSource, setUploadSource] = useState("");
  const [uploadLicense, setUploadLicense] = useState("CC-BY-4.0");
  const [uploadAttribution, setUploadAttribution] = useState("");

  const loadAssets = useCallback(async () => {
    try {
      const res = await api.signAssets();
      setAssets(res.assets);
      setFingerspelling(res.fingerspelling_available);
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAssets();
  }, [loadAssets]);

  const categories = useMemo(() => {
    const set = new Set<string>();
    for (const e of vocabulary?.entries ?? []) {
      if (e.category) set.add(e.category);
    }
    return Array.from(set).sort();
  }, [vocabulary]);

  const assetsByGloss = useMemo(() => {
    const map = new Map<string, SignAsset[]>();
    for (const a of assets) {
      const list = map.get(a.gloss) ?? [];
      list.push(a);
      map.set(a.gloss, list);
    }
    return map;
  }, [assets]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (vocabulary?.entries ?? []).filter((e) => {
      if (statusFilter !== "all" && e.validation.status !== statusFilter) return false;
      if (categoryFilter !== "all" && e.category !== categoryFilter) return false;
      const gAssets = assetsByGloss.get(e.gloss) ?? [];
      if (assetFilter === "with_asset" && gAssets.length === 0) return false;
      if (assetFilter === "no_asset" && gAssets.length > 0) return false;
      if (!q) return true;
      return (
        e.gloss.toLowerCase().includes(q) ||
        e.english.toLowerCase().includes(q) ||
        (e.tamil && e.tamil.toLowerCase().includes(q)) ||
        e.english_synonyms.some((s) => s.toLowerCase().includes(q)) ||
        e.tamil_synonyms.some((s) => s.toLowerCase().includes(q))
      );
    });
  }, [vocabulary, query, statusFilter, categoryFilter, assetFilter, assetsByGloss]);

  const openEntry = (entry: VocabularyEntry) => {
    setSelected(entry);
    setValStatus(entry.validation.status === "rejected" ? "rejected" : "validated");
    setValidatedBy(entry.validation.validated_by ?? "");
    setReference(entry.validation.reference ?? "");
    setMotion(entry.motion ?? "");
    setHands(entry.hands ?? "");
    setNotes(entry.validation.notes ?? "");
    setUploadGloss(entry.gloss);
  };

  const submitValidation = async () => {
    if (!selected) return;
    try {
      const updated = await api.validateSign(selected.gloss, {
        status: valStatus,
        validated_by: validatedBy.trim() || undefined,
        reference: reference.trim() || undefined,
        notes: notes.trim() || undefined,
        motion: motion || undefined,
        hands: hands || undefined,
      });
      setSelected(updated);
      setBanner({
        tone: "mint",
        text: `Updated validation for ${updated.gloss} (${updated.validation.status}).`,
      });
      await refreshCore();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const submitNewSign = async () => {
    try {
      await api.addSign({
        gloss: newGloss.trim().toUpperCase(),
        english: newEnglish.trim(),
        tamil: newTamil.trim() || null,
        category: newCategory.trim() || null,
      });
      setShowAddSign(false);
      setNewGloss("");
      setNewEnglish("");
      setNewTamil("");
      setBanner({
        tone: "info",
        text: "Candidate sign added as unvalidated. Validate with reviewer + reference before use.",
      });
      await refreshCore();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const submitAssetUpload = async () => {
    if (!uploadFile || !uploadGloss || !uploadSource || !uploadLicense) return;
    const fd = new FormData();
    fd.append("file", uploadFile);
    fd.append("gloss", uploadGloss.trim().toUpperCase());
    fd.append("source", uploadSource.trim());
    fd.append("license", uploadLicense.trim());
    if (uploadAttribution.trim()) fd.append("attribution", uploadAttribution.trim());
    try {
      await api.uploadSignAsset(fd);
      setShowUpload(false);
      setUploadFile(null);
      setBanner({
        tone: "info",
        text: `Uploaded asset for ${uploadGloss} (pending validation).`,
      });
      await loadAssets();
      await refreshCore();
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  if (loading && !vocabulary) {
    return <LoadingPanel label="Loading ISL vocabulary & sign asset library…" />;
  }

  const selectedAssets = selected ? assetsByGloss.get(selected.gloss) ?? [] : [];

  return (
    <div className="space-y-6">
      <SectionHeader
        code="06 / VALIDATION-GATED VOCABULARY"
        title="Sign Dictionary"
        subtitle="Browse ISL glosses, meaning equivalents, and licensed sign media. Unvalidated or rejected entries are never presented as verified."
        actions={
          <>
            <Button
              size="sm"
              variant="secondary"
              onClick={async () => {
                const res = await api.syncSignAssets();
                setBanner({
                  tone: "info",
                  text: `Manifest sync: ${res.synced} synced, ${res.skipped} skipped.`,
                });
                await loadAssets();
                await refreshCore();
              }}
            >
              <RefreshCw className="h-3.5 w-3.5" /> Sync Manifest
            </Button>
            <Button size="sm" variant="secondary" onClick={() => setShowUpload(true)}>
              <Upload className="h-3.5 w-3.5" /> Upload Sign Asset
            </Button>
            <Button size="sm" variant="primary" onClick={() => setShowAddSign(true)}>
              <Plus className="h-3.5 w-3.5" /> Add Candidate Sign
            </Button>
          </>
        }
      />

      {banner && <AlertBanner tone={banner.tone} message={banner.text} />}

      {vocabulary && (
        <AlertBanner
          tone={vocabulary.summary.usable > 0 ? "info" : "warning"}
          title={`${vocabulary.summary.usable} usable / ${vocabulary.summary.total} candidate signs · Fingerspelling ${fingerspelling ? "available" : "unavailable"}`}
          message={vocabulary.notice}
        />
      )}

      {/* Search & Filter Controls */}
      <Panel className="p-4">
        <div className="grid gap-3 md:grid-cols-4">
          <div className="relative md:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8A97A8]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search gloss (e.g. THANK_YOU), English, Tamil, or synonym…"
              aria-label="Search sign dictionary"
              className="w-full rounded-md border border-white/[0.12] bg-[#080B10] py-2 pl-9 pr-3 text-sm text-[#F4F7FB] placeholder:text-[#8A97A8]/60"
            />
          </div>

          <select
            aria-label="Filter by validation status"
            value={statusFilter}
            onChange={(e) =>
              setStatusFilter(e.target.value as "all" | "validated" | "unvalidated" | "rejected")
            }
            className="rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-2 text-xs text-[#F4F7FB]"
          >
            <option value="all">All validation states</option>
            <option value="validated">Validated only</option>
            <option value="unvalidated">Unvalidated (candidate)</option>
            <option value="rejected">Rejected</option>
          </select>

          <div className="flex gap-2">
            <select
              aria-label="Filter by category"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="flex-1 rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
            >
              <option value="all">All categories</option>
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter by asset availability"
              value={assetFilter}
              onChange={(e) =>
                setAssetFilter(e.target.value as "all" | "with_asset" | "no_asset")
              }
              className="flex-1 rounded-md border border-white/[0.12] bg-[#080B10] px-2.5 py-2 text-xs text-[#F4F7FB]"
            >
              <option value="all">All media</option>
              <option value="with_asset">Has media asset</option>
              <option value="no_asset">No media asset</option>
            </select>
          </div>
        </div>
      </Panel>

      {/* Sign Grid */}
      {filtered.length === 0 ? (
        <EmptyState
          icon={BookOpen}
          title="No Signs Match Your Filters"
          description="Clear search filters or add a new candidate sign to the vocabulary."
        />
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((entry) => {
            const entryAssets = assetsByGloss.get(entry.gloss) ?? [];
            const validatedAsset = entryAssets.find((a) => a.validation_status === "validated");
            const previewAsset = validatedAsset ?? entryAssets[0] ?? null;

            return (
              <Panel
                key={entry.gloss}
                className="flex flex-col justify-between p-4 transition-colors hover:border-white/25"
              >
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="font-mono text-base font-bold text-[#F4F7FB]">
                        {entry.gloss}
                      </h3>
                      <p className="text-xs text-[#8A97A8]">
                        {entry.category ?? "uncategorized"}
                        {entry.motion ? ` · ${entry.motion}` : ""}
                        {entry.hands ? ` · ${entry.hands}-hand` : ""}
                      </p>
                    </div>
                    <StatusBadge label={entry.validation.status} />
                  </div>

                  <div className="rounded border border-white/[0.06] bg-[#080B10] px-3 py-2 text-sm">
                    <p className="text-[#F4F7FB]">
                      <span className="font-mono text-[10px] text-[#8A97A8]">EN </span>
                      {entry.english}
                    </p>
                    <p className="mt-0.5 text-[#F4F7FB]">
                      <span className="font-mono text-[10px] text-[#8A97A8]">TA </span>
                      {entry.tamil || "—"}
                    </p>
                  </div>

                  {/* Asset availability honesty */}
                  <div className="flex items-center justify-between text-xs">
                    <span className="inline-flex items-center gap-1.5 text-[#8A97A8]">
                      <Film className="h-3.5 w-3.5" />
                      {validatedAsset ? (
                        <span className="text-[#63E6BE]">
                          Verified {validatedAsset.asset_type} ({validatedAsset.source})
                        </span>
                      ) : previewAsset ? (
                        <span className="text-[#F6C76A]">
                          Unverified asset ({previewAsset.validation_status})
                        </span>
                      ) : (
                        <span>No media asset</span>
                      )}
                    </span>
                    <span className="font-mono text-[11px] text-[#8A97A8]">
                      {entry.sample_count} samples
                    </span>
                  </div>
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-white/[0.08] pt-3">
                  <span className="font-mono text-[10px] text-[#8A97A8]">
                    {entry.usable ? "USABLE IN PIPELINE" : "BLOCKED UNTIL VALIDATED"}
                  </span>
                  <Button size="sm" variant="secondary" onClick={() => openEntry(entry)}>
                    Inspect &amp; Preview
                  </Button>
                </div>
              </Panel>
            );
          })}
        </div>
      )}

      {/* Sign Detail, Media Playback & Validation Modal */}
      <Modal
        open={Boolean(selected)}
        onClose={() => setSelected(null)}
        title={selected ? `${selected.gloss} — ${selected.english}` : "Sign Detail"}
        subtitle={selected ? `Tamil: ${selected.tamil ?? "—"} · Status: ${selected.validation.status}` : undefined}
        maxWidth="max-w-2xl"
      >
        {selected && (
          <div className="space-y-5">
            {selected.validation.status !== "validated" && (
              <AlertBanner
                tone="warning"
                title="Unverified Sign Entry"
                message="This sign has not been verified by a qualified ISL signer or authoritative dictionary reference. It cannot be used for recognition or recording in strict mode."
              />
            )}

            {/* Assets list & playback preview */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-[#F4F7FB]">
                  Sign Media Assets ({selectedAssets.length})
                </h3>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => {
                    setUploadGloss(selected.gloss);
                    setShowUpload(true);
                  }}
                >
                  <Upload className="h-3.5 w-3.5" /> Attach Asset
                </Button>
              </div>

              {selectedAssets.length === 0 ? (
                <div className="rounded border border-dashed border-white/[0.12] bg-[#080B10] p-4 text-center text-xs text-[#8A97A8]">
                  No sign videos or animations attached to {selected.gloss}. Voice-to-Sign will
                  render a labelled text fallback.
                </div>
              ) : (
                selectedAssets.map((asset) => (
                  <div
                    key={asset.id}
                    className="space-y-2.5 rounded-md border border-white/[0.1] bg-[#080B10] p-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <StatusBadge label={asset.validation_status} />
                      <span className="font-mono text-[11px] text-[#8A97A8]">
                        {asset.asset_type} · {asset.source} · {asset.license}
                      </span>
                    </div>

                    {asset.asset_type === "video" ? (
                      <video
                        src={mediaUrl(asset.url)}
                        controls
                        muted
                        loop
                        playsInline
                        className="max-h-56 w-full rounded bg-black"
                      />
                    ) : (
                      <img
                        src={mediaUrl(asset.url)}
                        alt={selected.gloss}
                        className="mx-auto max-h-56 rounded bg-black object-contain"
                      />
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="text-[#8A97A8]">
                        Attribution: {asset.attribution || "—"}
                      </span>
                      {asset.validation_status !== "validated" && (
                        <Button
                          size="sm"
                          variant="mint"
                          onClick={async () => {
                            await api.validateSignAsset(asset.id, {
                              status: "validated",
                              validated_by: validatedBy.trim() || "local_reviewer",
                            });
                            await loadAssets();
                            await refreshCore();
                          }}
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" /> Mark Asset Validated
                        </Button>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>

            {/* Sign Vocabulary Validation Form */}
            <div className="space-y-3 border-t border-white/[0.08] pt-4">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-[#438CFF]" />
                <h3 className="font-display text-sm font-semibold text-[#F4F7FB]">
                  Human Sign Validation Record
                </h3>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="space-y-1 text-xs">
                  <span className="text-[#8A97A8]">Validation Status</span>
                  <select
                    value={valStatus}
                    onChange={(e) =>
                      setValStatus(e.target.value as "validated" | "unvalidated" | "rejected")
                    }
                    className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                  >
                    <option value="validated">validated (usable)</option>
                    <option value="unvalidated">unvalidated</option>
                    <option value="rejected">rejected</option>
                  </select>
                </label>

                <label className="space-y-1 text-xs">
                  <span className="text-[#8A97A8]">Validated By (required for validated)</span>
                  <input
                    value={validatedBy}
                    onChange={(e) => setValidatedBy(e.target.value)}
                    placeholder="e.g. ISL Signer / Reviewer name"
                    className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                  />
                </label>

                <label className="space-y-1 text-xs sm:col-span-2">
                  <span className="text-[#8A97A8]">Authoritative Reference (required for validated)</span>
                  <input
                    value={reference}
                    onChange={(e) => setReference(e.target.value)}
                    placeholder="e.g. ISLRTC ISL Dictionary entry or local ISL signer session"
                    className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                  />
                </label>

                <label className="space-y-1 text-xs">
                  <span className="text-[#8A97A8]">Motion Type</span>
                  <select
                    value={motion}
                    onChange={(e) => setMotion(e.target.value as "static" | "dynamic" | "")}
                    className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                  >
                    <option value="">Unspecified</option>
                    <option value="static">static</option>
                    <option value="dynamic">dynamic</option>
                  </select>
                </label>

                <label className="space-y-1 text-xs">
                  <span className="text-[#8A97A8]">Hands Used</span>
                  <select
                    value={hands}
                    onChange={(e) => setHands(e.target.value as "one" | "two" | "")}
                    className="w-full rounded border border-white/[0.12] bg-[#080B10] px-2.5 py-1.5 text-xs text-[#F4F7FB]"
                  >
                    <option value="">Unspecified</option>
                    <option value="one">one</option>
                    <option value="two">two</option>
                  </select>
                </label>
              </div>

              <Button variant="primary" size="sm" onClick={() => void submitValidation()}>
                Save Validation Record
              </Button>
            </div>
          </div>
        )}
      </Modal>

      {/* Add Candidate Sign Modal */}
      <Modal
        open={showAddSign}
        onClose={() => setShowAddSign(false)}
        title="Add Candidate Sign"
        subtitle="New signs start unvalidated until reviewed with a reference."
      >
        <div className="space-y-3 text-xs">
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Gloss (UPPER_SNAKE_CASE)</span>
            <input
              value={newGloss}
              onChange={(e) => setNewGloss(e.target.value)}
              placeholder="e.g. GOOD_MORNING"
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 font-mono text-[#F4F7FB]"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">English Meaning</span>
            <input
              value={newEnglish}
              onChange={(e) => setNewEnglish(e.target.value)}
              placeholder="e.g. good morning"
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Tamil Meaning (optional)</span>
            <input
              value={newTamil}
              onChange={(e) => setNewTamil(e.target.value)}
              placeholder="e.g. காலை வணக்கம்"
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Category</span>
            <input
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value)}
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
            />
          </label>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" size="sm" onClick={() => setShowAddSign(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!newGloss.trim() || !newEnglish.trim()}
              onClick={() => void submitNewSign()}
            >
              Create Candidate Sign
            </Button>
          </div>
        </div>
      </Modal>

      {/* Upload Sign Asset Modal */}
      <Modal
        open={showUpload}
        onClose={() => setShowUpload(false)}
        title="Upload Sign Video / Animation"
        subtitle="Accepted: .mp4, .webm, .gif, .webp, .png, .jpg (≤ 50 MB). Starts pending review."
      >
        <div className="space-y-3 text-xs">
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Gloss (UPPER_SNAKE_CASE or FS_A..FS_Z)</span>
            <input
              value={uploadGloss}
              onChange={(e) => setUploadGloss(e.target.value)}
              placeholder="HELLO"
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 font-mono text-[#F4F7FB]"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Media File</span>
            <input
              type="file"
              accept=".mp4,.webm,.gif,.webp,.png,.jpg,.jpeg"
              onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
              className="w-full text-[#8A97A8]"
            />
          </label>
          <div className="grid gap-2 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-[#8A97A8]">Source</span>
              <input
                value={uploadSource}
                onChange={(e) => setUploadSource(e.target.value)}
                placeholder="e.g. ISLRTC / Self-recorded"
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-[#8A97A8]">License</span>
              <input
                value={uploadLicense}
                onChange={(e) => setUploadLicense(e.target.value)}
                className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
              />
            </label>
          </div>
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Attribution (optional)</span>
            <input
              value={uploadAttribution}
              onChange={(e) => setUploadAttribution(e.target.value)}
              className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
            />
          </label>
          <div className="flex items-center gap-2 rounded border border-[#F6C76A]/30 bg-[#F6C76A]/10 p-2.5 text-[#FCE4B3]">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>Uploaded assets require validation before Voice-to-Sign playback uses them.</span>
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" size="sm" onClick={() => setShowUpload(false)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!uploadFile || !uploadGloss.trim() || !uploadSource.trim()}
              onClick={() => void submitAssetUpload()}
            >
              Upload Asset
            </Button>
          </div>
        </div>
      </Modal>
    </div>
  );
}
