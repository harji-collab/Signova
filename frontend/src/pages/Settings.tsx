import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Cpu,
  HardDrive,
  Mic,
  RefreshCw,
  Shield,
  Sliders,
  Trash2,
  Volume2,
} from "lucide-react";
import { LandmarkCanvas } from "../components/LandmarkCanvas";
import {
  AlertBanner,
  Button,
  LoadingPanel,
  Modal,
  Panel,
  SectionHeader,
  StatusBadge,
  stateToTone,
} from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, ApiError } from "../lib/api";
import { listSpeechVoices, speak } from "../lib/speech";
import type {
  AdaptationStatus,
  DeleteScope,
  LandmarkFrame,
  LanguageCode,
  PrivacySummary,
} from "../lib/types";
import { useLandmarkStream } from "../lib/useLandmarkStream";

export default function Settings() {
  const {
    userId,
    systemStatus,
    profile,
    updateProfile,
    prefs,
    updatePrefs,
    devices,
    refreshDevices,
    refreshCore,
  } = useApp();

  const [privacy, setPrivacy] = useState<PrivacySummary | null>(null);
  const [adaptation, setAdaptation] = useState<AdaptationStatus | null>(null);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState<{ tone: "info" | "mint" | "danger" | "warning"; text: string } | null>(null);

  // Profile form local state
  const [displayName, setDisplayName] = useState("");
  const [dominantHand, setDominantHand] = useState<"right" | "left">("right");
  const [prefLang, setPrefLang] = useState<LanguageCode>("en");
  const [thresholdOffset, setThresholdOffset] = useState(0);
  const [savingProfile, setSavingProfile] = useState(false);

  // Calibration capture
  const [calibrating, setCalibrating] = useState(false);
  const calFrames = useRef<LandmarkFrame[]>([]);
  const calCapturing = useRef(false);

  // Delete dialog
  const [deleteModalOpen, setDeleteModalOpen] = useState(false);
  const [deleteScope, setDeleteScope] = useState<DeleteScope>("all");
  const [deleteConfirmText, setDeleteConfirmText] = useState("");

  const loadExtra = useCallback(async () => {
    try {
      const [p, a] = await Promise.all([api.privacySummary(), api.adaptationStatus()]);
      setPrivacy(p);
      setAdaptation(a);
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadExtra();
  }, [loadExtra]);

  useEffect(() => {
    if (!profile) return;
    setDisplayName(profile.display_name);
    setDominantHand(profile.dominant_hand);
    setPrefLang(profile.preferred_language);
    setThresholdOffset(profile.threshold_offset);
  }, [profile]);

  useEffect(() => {
    const refreshVoices = () => setVoices(listSpeechVoices());
    refreshVoices();
    if ("speechSynthesis" in window) {
      window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
      return () => window.speechSynthesis.removeEventListener("voiceschanged", refreshVoices);
    }
  }, []);

  const calStream = useLandmarkStream(
    "settings-calibration",
    (frame) => {
      if (calCapturing.current && calFrames.current.length < 150) {
        calFrames.current.push(frame);
      }
    },
    30,
    { useFace: false, usePose: true, deviceId: prefs.cameraId || undefined },
  );

  const runCalibration = async () => {
    setBanner(null);
    setCalibrating(true);
    try {
      if (!calStream.running) await calStream.start(prefs.cameraId || undefined);
      calFrames.current = [];
      calCapturing.current = true;
      await new Promise((r) => setTimeout(r, 2500));
      calCapturing.current = false;
      const res = await api.calibrate(calFrames.current, userId);
      calStream.stop();
      setBanner({
        tone: "mint",
        text: `Rest zone calibrated (y=${Number(res.calibration.rest_zone_y ?? 0).toFixed(3)}).`,
      });
      await refreshCore();
    } catch (e) {
      calCapturing.current = false;
      calStream.stop();
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setCalibrating(false);
    }
  };

  const saveProfile = async () => {
    setSavingProfile(true);
    setBanner(null);
    try {
      await updateProfile({
        display_name: displayName.trim() || "Local User",
        dominant_hand: dominantHand,
        preferred_language: prefLang,
        threshold_offset: thresholdOffset,
      });
      setBanner({ tone: "mint", text: "Profile and recognition settings saved." });
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    } finally {
      setSavingProfile(false);
    }
  };

  const toggleConsent = async (
    key:
      | "consent_store_corrections"
      | "consent_training_samples"
      | "consent_adaptation_examples"
      | "consent_external_upload",
    value: boolean,
  ) => {
    try {
      await updateProfile({ [key]: value });
      setBanner({ tone: "info", text: "Privacy consent preference updated." });
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  const executeDelete = async () => {
    if (deleteConfirmText !== "DELETE") return;
    try {
      const res = await api.deleteData(deleteScope);
      setDeleteModalOpen(false);
      setDeleteConfirmText("");
      setBanner({
        tone: "mint",
        text: `Deleted local records: ${JSON.stringify(res.deleted)}`,
      });
      await Promise.all([loadExtra(), refreshCore()]);
    } catch (e) {
      setBanner({ tone: "danger", text: (e as ApiError).message });
    }
  };

  if (loading && !profile) {
    return <LoadingPanel label="Loading settings, devices & privacy summary…" />;
  }

  const llm = systemStatus?.components?.llm;
  const effAccept = Math.min(0.99, Math.max(0.4, 0.85 + thresholdOffset));
  const effUncertain = Math.min(effAccept - 0.05, Math.max(0.25, 0.55 + thresholdOffset));

  return (
    <div className="space-y-6">
      <SectionHeader
        code="07 / DEVICE, LANGUAGE & PRIVACY"
        title="Settings"
        subtitle="Configure local hardware devices, recognition confidence gates, speech synthesis, external service consent, and local data lifecycle."
        actions={
          <Button size="sm" variant="secondary" onClick={() => void refreshDevices()}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh Devices
          </Button>
        }
      />

      {banner && <AlertBanner tone={banner.tone} message={banner.text} />}

      <div className="grid gap-5 lg:grid-cols-2">
        {/* Hardware Device Selection */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <Camera className="h-4 w-4 text-[#438CFF]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Camera &amp; Microphone Selection
            </h2>
          </div>

          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="flex items-center gap-1.5 text-[#8A97A8]">
                <Camera className="h-3.5 w-3.5" /> Camera Input ({devices.cameras.length} found)
              </span>
              <select
                value={prefs.cameraId}
                onChange={(e) => updatePrefs({ cameraId: e.target.value })}
                className="w-full rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
              >
                <option value="">System default camera</option>
                {devices.cameras.map((cam, i) => (
                  <option key={cam.deviceId || i} value={cam.deviceId}>
                    {cam.label || `Camera ${i + 1} (${cam.deviceId.slice(0, 8)})`}
                  </option>
                ))}
              </select>
            </label>

            <label className="block space-y-1">
              <span className="flex items-center gap-1.5 text-[#8A97A8]">
                <Mic className="h-3.5 w-3.5" /> Microphone Input ({devices.microphones.length} found)
              </span>
              <select
                value={prefs.micId}
                onChange={(e) => updatePrefs({ micId: e.target.value })}
                className="w-full rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
              >
                <option value="">System default microphone</option>
                {devices.microphones.map((mic, i) => (
                  <option key={mic.deviceId || i} value={mic.deviceId}>
                    {mic.label || `Microphone ${i + 1} (${mic.deviceId.slice(0, 8)})`}
                  </option>
                ))}
              </select>
            </label>

            <p className="text-[11px] text-[#8A97A8]">
              Note: Browser security only reveals full device labels after camera/mic permission has
              been granted once. Only one camera stream is active app-wide at any time.
            </p>
          </div>
        </Panel>

        {/* Language, Speech Voice & Playback Speed */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <Volume2 className="h-4 w-4 text-[#63E6BE]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Language, Speech Voice &amp; Playback
            </h2>
          </div>

          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="text-[#8A97A8]">Preferred Language</span>
              <select
                value={prefLang}
                onChange={(e) => setPrefLang(e.target.value as LanguageCode)}
                className="w-full rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
              >
                <option value="en">English (en)</option>
                <option value="ta">Tamil (ta)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[#8A97A8]">
                SpeechSynthesis Voice ({voices.length} OS voices)
              </span>
              <div className="flex gap-2">
                <select
                  value={prefs.speechVoiceUri}
                  onChange={(e) => updatePrefs({ speechVoiceUri: e.target.value })}
                  className="flex-1 rounded-md border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
                >
                  <option value="">Automatic best match ({prefLang})</option>
                  {voices.map((v) => (
                    <option key={v.voiceURI} value={v.voiceURI}>
                      {v.name} ({v.lang})
                    </option>
                  ))}
                </select>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() =>
                    speak(
                      prefLang === "ta"
                        ? "வணக்கம், சிக்னோவா தயாராக உள்ளது."
                        : "Hello, SIGNOVA speech output is ready.",
                      prefLang,
                      prefs.playbackSpeed,
                      prefs.speechVoiceUri,
                    )
                  }
                >
                  Test
                </Button>
              </div>
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[#8A97A8]">
                <span>Default Sign &amp; Speech Playback Speed</span>
                <span className="font-mono text-[#F4F7FB]">{prefs.playbackSpeed}×</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.5}
                step={0.25}
                value={prefs.playbackSpeed}
                onChange={(e) => updatePrefs({ playbackSpeed: Number(e.target.value) })}
                className="w-full"
              />
            </label>
          </div>
        </Panel>

        {/* Recognition Confidence & Rest-Zone Calibration */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <Sliders className="h-4 w-4 text-[#438CFF]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Recognition Confidence &amp; Profile
            </h2>
          </div>

          <div className="space-y-3 text-xs">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="text-[#8A97A8]">Profile Display Name</span>
                <input
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[#8A97A8]">Dominant Signing Hand</span>
                <select
                  value={dominantHand}
                  onChange={(e) => setDominantHand(e.target.value as "right" | "left")}
                  className="w-full rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 text-[#F4F7FB]"
                >
                  <option value="right">Right hand</option>
                  <option value="left">Left hand</option>
                </select>
              </label>
            </div>

            <label className="block space-y-1.5">
              <div className="flex justify-between">
                <span className="text-[#8A97A8]">Confidence Threshold Offset (-0.20 to +0.20)</span>
                <span className="font-mono text-[#F4F7FB]">
                  {thresholdOffset >= 0 ? `+${thresholdOffset.toFixed(2)}` : thresholdOffset.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={-0.2}
                max={0.2}
                step={0.01}
                value={thresholdOffset}
                onChange={(e) => setThresholdOffset(Number(e.target.value))}
                className="w-full"
              />
              <p className="font-mono text-[11px] text-[#8A97A8]">
                Effective gates: Auto-accept ≥ {(effAccept * 100).toFixed(0)}% · Uncertain ≥{" "}
                {(effUncertain * 100).toFixed(0)}%
              </p>
            </label>

            <Button
              size="sm"
              variant="primary"
              disabled={savingProfile}
              onClick={() => void saveProfile()}
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              {savingProfile ? "Saving…" : "Save Profile & Thresholds"}
            </Button>
          </div>

          {/* Rest-Zone Calibration */}
          <div className="border-t border-white/[0.08] pt-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#F4F7FB]">Rest-Zone Calibration</span>
              <span className="font-mono text-[11px] text-[#8A97A8]">
                {profile?.calibration?.rest_zone_y != null
                  ? `y=${Number(profile.calibration.rest_zone_y).toFixed(3)}`
                  : "Not calibrated"}
              </span>
            </div>
            {calStream.running && (
              <div className="relative aspect-[4/3] w-48 overflow-hidden rounded border border-white/[0.12] bg-black">
                <video
                  ref={calStream.videoRef}
                  muted
                  playsInline
                  className="h-full w-full -scale-x-100 object-cover"
                />
                <LandmarkCanvas
                  frame={calStream.lastFrame}
                  mirrored
                  showHands
                  showPose
                  className="absolute inset-0 h-full w-full"
                />
              </div>
            )}
            <Button
              size="sm"
              variant="secondary"
              disabled={calibrating}
              onClick={() => void runCalibration()}
            >
              {calibrating
                ? "Hold hands in resting lap (2.5s)…"
                : "Calibrate Resting Position (2.5s)"}
            </Button>
          </div>
        </Panel>

        {/* Ollama & Adaption Labs Configuration Status */}
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <Cpu className="h-4 w-4 text-[#63E6BE]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Ollama &amp; Adaption Labs Status
            </h2>
          </div>

          <div className="space-y-3 text-xs">
            <div className="rounded border border-white/[0.08] bg-[#080B10] p-3 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#F4F7FB]">Ollama Local LLM</span>
                <StatusBadge
                  label={llm?.state ?? "unknown"}
                  tone={stateToTone(llm?.state ?? "neutral")}
                />
              </div>
              <p className="text-[#8A97A8]">{llm?.detail ?? "Checking Ollama…"}</p>
              {llm?.meta?.url != null && (
                <p className="font-mono text-[11px] text-[#8A97A8]">
                  Endpoint: {String(llm.meta.url)} · Target: {String(llm.meta.model)}
                </p>
              )}
              {llm?.setup_steps?.length ? (
                <ol className="list-decimal pl-4 pt-1 text-[11px] text-[#F6C76A]">
                  {llm.setup_steps.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ol>
              ) : null}
            </div>

            <div className="rounded border border-white/[0.08] bg-[#080B10] p-3 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#F4F7FB]">Adaption Labs</span>
                <StatusBadge
                  label={adaptation?.state ?? "unknown"}
                  tone={stateToTone(adaptation?.state ?? "neutral")}
                />
              </div>
              <p className="text-[#8A97A8]">{adaptation?.message ?? "Checking…"}</p>
              {adaptation?.setup_steps?.length ? (
                <ol className="list-decimal pl-4 pt-1 text-[11px] text-[#F6C76A]">
                  {adaptation.setup_steps.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ol>
              ) : null}
            </div>
          </div>
        </Panel>
      </div>

      {/* Privacy Consent & Local Data Deletion */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <Shield className="h-4 w-4 text-[#63E6BE]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Privacy &amp; Consent Controls
            </h2>
          </div>

          <div className="space-y-3 text-xs">
            {[
              {
                key: "consent_store_corrections" as const,
                label: "Store user gesture & sentence corrections locally",
                val: profile?.consent_store_corrections ?? false,
              },
              {
                key: "consent_training_samples" as const,
                label: "Allow approved gesture corrections to enter local training datasets",
                val: profile?.consent_training_samples ?? false,
              },
              {
                key: "consent_adaptation_examples" as const,
                label: "Allow approved sentence corrections as local adaptation examples",
                val: profile?.consent_adaptation_examples ?? false,
              },
              {
                key: "consent_external_upload" as const,
                label: "Allow explicit upload of consented text examples to Adaption Labs",
                val: profile?.consent_external_upload ?? false,
              },
            ].map((item) => (
              <label
                key={item.key}
                className="flex items-start justify-between gap-3 rounded border border-white/[0.08] bg-[#080B10] p-3"
              >
                <span className="text-[#F4F7FB]">{item.label}</span>
                <input
                  type="checkbox"
                  checked={item.val}
                  onChange={(e) => void toggleConsent(item.key, e.target.checked)}
                />
              </label>
            ))}
          </div>
        </Panel>

        <Panel className="p-5 space-y-4">
          <div className="flex items-center gap-2 border-b border-white/[0.08] pb-3">
            <HardDrive className="h-4 w-4 text-[#FF626E]" />
            <h2 className="font-display text-base font-semibold text-[#F4F7FB]">
              Local Data Inventory &amp; Deletion
            </h2>
          </div>

          {privacy && (
            <div className="space-y-3 text-xs">
              <div className="flex flex-wrap gap-2">
                <StatusBadge
                  label={`camera frames stored: ${privacy.stores_camera_frames ? "yes" : "no"}`}
                  tone="mint"
                />
                <StatusBadge
                  label={`audio stored: ${privacy.stores_audio ? "yes" : "no"}`}
                  tone="mint"
                />
              </div>

              <div className="grid grid-cols-2 gap-2 rounded border border-white/[0.08] bg-[#080B10] p-3 font-mono text-[11px]">
                {Object.entries(privacy.counts).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2">
                    <span className="text-[#8A97A8]">{k.replace(/_/g, " ")}</span>
                    <span className="font-semibold text-[#F4F7FB]">{v}</span>
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <select
                  aria-label="Select deletion scope"
                  value={deleteScope}
                  onChange={(e) => setDeleteScope(e.target.value as DeleteScope)}
                  className="flex-1 rounded border border-white/[0.12] bg-[#080B10] px-3 py-2 font-mono text-xs text-[#F4F7FB]"
                >
                  <option value="all">All local data (samples, feedback, profiles, models)</option>
                  <option value="samples">Landmark samples &amp; dataset versions</option>
                  <option value="feedback">Feedback queue items</option>
                  <option value="language_examples">Language adaptation examples</option>
                  <option value="adaptation_jobs">Adaptation jobs</option>
                  <option value="models">Trained gesture models</option>
                  <option value="profiles">User profiles &amp; calibration</option>
                </select>
                <Button
                  size="sm"
                  variant="danger"
                  onClick={() => {
                    setDeleteConfirmText("");
                    setDeleteModalOpen(true);
                  }}
                >
                  <Trash2 className="h-3.5 w-3.5" /> Delete Data…
                </Button>
              </div>
            </div>
          )}
        </Panel>
      </div>

      {/* Typed DELETE Confirmation Modal */}
      <Modal
        open={deleteModalOpen}
        onClose={() => setDeleteModalOpen(false)}
        title="Confirm Permanent Local Data Deletion"
        subtitle={`Scope: ${deleteScope}. This action cannot be undone.`}
      >
        <div className="space-y-4 text-xs">
          <AlertBanner
            tone="danger"
            message={`You are about to permanently delete '${deleteScope}' from local SIGNOVA storage.`}
          />
          <label className="block space-y-1">
            <span className="text-[#8A97A8]">Type DELETE to confirm:</span>
            <input
              value={deleteConfirmText}
              onChange={(e) => setDeleteConfirmText(e.target.value)}
              placeholder="DELETE"
              className="w-full rounded border border-[#FF626E]/50 bg-[#080B10] px-3 py-2 font-mono text-[#F4F7FB]"
            />
          </label>
          <div className="flex justify-end gap-2">
            <Button size="sm" variant="secondary" onClick={() => setDeleteModalOpen(false)}>
              Cancel
            </Button>
            <Button
              size="sm"
              variant="danger"
              disabled={deleteConfirmText !== "DELETE"}
              onClick={() => void executeDelete()}
            >
              Permanently Delete
            </Button>
          </div>
        </div>
      </Modal>
    </div>
  );
}
