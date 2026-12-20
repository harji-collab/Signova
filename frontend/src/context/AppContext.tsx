import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { api, ApiError } from "../lib/api";
import { media, type MediaDevicesSnapshot } from "../lib/media";
import type {
  ModelsResponse,
  SystemStatusResponse,
  UserProfile,
  UserProfileUpdate,
  VocabularyResponse,
} from "../lib/types";

export type NavSection =
  | "overview"
  | "sign-to-voice"
  | "voice-to-sign"
  | "training-studio"
  | "model-intelligence"
  | "sign-dictionary"
  | "settings";

export const NAV_SECTIONS: { id: NavSection; label: string; shortLabel: string; code: string }[] = [
  { id: "overview", label: "Overview", shortLabel: "Overview", code: "01" },
  { id: "sign-to-voice", label: "Sign to Voice", shortLabel: "Sign→Voice", code: "02" },
  { id: "voice-to-sign", label: "Voice to Sign", shortLabel: "Voice→Sign", code: "03" },
  { id: "training-studio", label: "Training Studio", shortLabel: "Training", code: "04" },
  { id: "model-intelligence", label: "Model Intelligence", shortLabel: "Models", code: "05" },
  { id: "sign-dictionary", label: "Sign Dictionary", shortLabel: "Dictionary", code: "06" },
  { id: "settings", label: "Settings", shortLabel: "Settings", code: "07" },
];

export interface ClientPreferences {
  cameraId: string;
  micId: string;
  mirrorPreview: boolean;
  showHandOverlay: boolean;
  showPoseOverlay: boolean;
  showFaceOverlay: boolean;
  speechVoiceUri: string;
  playbackSpeed: number;
  /** Sign to Voice: speak recognised signs automatically (offline browser voice). */
  autoSpeak: boolean;
  useLlmGlossToText: boolean;
  useLlmTextToGloss: boolean;
}

const DEFAULT_PREFS: ClientPreferences = {
  cameraId: "",
  micId: "",
  mirrorPreview: true,
  showHandOverlay: true,
  showPoseOverlay: true,
  showFaceOverlay: false,
  speechVoiceUri: "",
  playbackSpeed: 1,
  autoSpeak: true,
  useLlmGlossToText: true,
  useLlmTextToGloss: false,
};

const PREFS_KEY = "signova.prefs.v1";

function loadPrefs(): ClientPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    return { ...DEFAULT_PREFS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PREFS;
  }
}

function parseHash(): NavSection {
  const hash = window.location.hash.replace(/^#\/?/, "") as NavSection;
  return NAV_SECTIONS.some((s) => s.id === hash) ? hash : "overview";
}

export interface MeasuredLatency {
  value: number;
  source: string;
  recordedAt: string;
}

interface AppContextValue {
  page: NavSection;
  navigate: (next: NavSection) => void;
  userId: string;
  backendState: "checking" | "online" | "offline";
  backendError: string | null;
  systemStatus: SystemStatusResponse | null;
  models: ModelsResponse | null;
  vocabulary: VocabularyResponse | null;
  profile: UserProfile | null;
  loadingCore: boolean;
  refreshCore: () => Promise<void>;
  updateProfile: (patch: UserProfileUpdate) => Promise<UserProfile>;
  prefs: ClientPreferences;
  updatePrefs: (patch: Partial<ClientPreferences>) => void;
  devices: MediaDevicesSnapshot;
  refreshDevices: () => Promise<void>;
  measuredLatency: MeasuredLatency | null;
  recordLatency: (ms: number, source: string) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const userId = (import.meta.env.VITE_DEFAULT_USER_ID as string | undefined) || "local";

  const [page, setPage] = useState<NavSection>(() => parseHash());
  const [backendState, setBackendState] = useState<"checking" | "online" | "offline">("checking");
  const [backendError, setBackendError] = useState<string | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [vocabulary, setVocabulary] = useState<VocabularyResponse | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [loadingCore, setLoadingCore] = useState(true);
  const [prefs, setPrefs] = useState<ClientPreferences>(loadPrefs);
  const [devices, setDevices] = useState<MediaDevicesSnapshot>({
    supported: typeof navigator !== "undefined" && Boolean(navigator.mediaDevices),
    secureContext: typeof window !== "undefined" ? Boolean(window.isSecureContext) : true,
    cameras: [],
    microphones: [],
  });
  const [measuredLatency, setMeasuredLatency] = useState<MeasuredLatency | null>(null);

  const navigate = useCallback((next: NavSection) => {
    setPage(next);
    if (window.location.hash !== `#${next}`) {
      window.history.pushState(null, "", `#${next}`);
    }
  }, []);

  useEffect(() => {
    const onHash = () => setPage(parseHash());
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }, []);

  const refreshDevices = useCallback(async () => {
    const snap = await media.enumerateDevices();
    setDevices(snap);
  }, []);

  const recordLatency = useCallback((ms: number, source: string) => {
    if (!Number.isFinite(ms) || ms < 0) return;
    setMeasuredLatency({
      value: Math.round(ms * 100) / 100,
      source,
      recordedAt: new Date().toISOString(),
    });
  }, []);

  const refreshCore = useCallback(async () => {
    setLoadingCore(true);
    try {
      await api.health();
      const [st, md, vc, usr] = await Promise.all([
        api.systemStatus(),
        api.models(),
        api.vocabulary(),
        api.user(userId),
      ]);
      setSystemStatus(st);
      setModels(md);
      setVocabulary(vc);
      setProfile(usr);
      setBackendState("online");
      setBackendError(null);
      const deployedLat =
        md.static.deployed?.latency_ms_mean ?? md.dynamic.deployed?.latency_ms_mean;
      if (typeof deployedLat === "number") {
        setMeasuredLatency((prev) =>
          prev ?? {
            value: deployedLat,
            source: `${md.static.deployed ? "Static MLP" : "Dynamic GRU"} benchmark`,
            recordedAt: new Date().toISOString(),
          },
        );
      }
    } catch (e) {
      const err = e as ApiError;
      setBackendState("offline");
      setBackendError(err.message || "Backend unreachable.");
    } finally {
      setLoadingCore(false);
    }
  }, [userId]);

  useEffect(() => {
    void refreshCore();
    void refreshDevices();
  }, [refreshCore, refreshDevices]);

  useEffect(() => {
    if (!navigator.mediaDevices?.addEventListener) return;
    const onChange = () => void refreshDevices();
    navigator.mediaDevices.addEventListener("devicechange", onChange);
    return () => navigator.mediaDevices.removeEventListener("devicechange", onChange);
  }, [refreshDevices]);

  const updatePrefs = useCallback((patch: Partial<ClientPreferences>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(PREFS_KEY, JSON.stringify(next));
      } catch {
        /* ignore storage quota errors */
      }
      return next;
    });
  }, []);

  const updateProfile = useCallback(
    async (patch: UserProfileUpdate) => {
      const updated = await api.updateUser(patch, userId);
      setProfile(updated);
      return updated;
    },
    [userId],
  );

  const value = useMemo<AppContextValue>(
    () => ({
      page,
      navigate,
      userId,
      backendState,
      backendError,
      systemStatus,
      models,
      vocabulary,
      profile,
      loadingCore,
      refreshCore,
      updateProfile,
      prefs,
      updatePrefs,
      devices,
      refreshDevices,
      measuredLatency,
      recordLatency,
    }),
    [
      page,
      navigate,
      userId,
      backendState,
      backendError,
      systemStatus,
      models,
      vocabulary,
      profile,
      loadingCore,
      refreshCore,
      updateProfile,
      prefs,
      updatePrefs,
      devices,
      refreshDevices,
      measuredLatency,
      recordLatency,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useApp must be used inside AppProvider");
  return ctx;
}
