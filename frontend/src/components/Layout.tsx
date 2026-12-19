import { useEffect, useState, type ReactNode } from "react";
import { MotionConfig } from "framer-motion";
import {
  Activity,
  BookOpen,
  Cpu,
  Database,
  Hand,
  Menu,
  Mic,
  RefreshCw,
  Settings as SettingsIcon,
  ShieldCheck,
  X,
} from "lucide-react";
import { NAV_SECTIONS, useApp, type NavSection } from "../context/AppContext";
import { media } from "../lib/media";
import { BackendOfflineBanner, StatusBadge } from "./ui";

const NAV_ICONS: Record<NavSection, React.ComponentType<{ className?: string }>> = {
  overview: Activity,
  "sign-to-voice": Hand,
  "voice-to-sign": Mic,
  "training-studio": Database,
  "model-intelligence": Cpu,
  "sign-dictionary": BookOpen,
  settings: SettingsIcon,
};

export function Layout({ children }: { children: ReactNode }) {
  const {
    page,
    navigate,
    backendState,
    backendError,
    systemStatus,
    models,
    refreshCore,
    loadingCore,
  } = useApp();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [cameraActive, setCameraActive] = useState(media.cameraActive);

  useEffect(() => {
    const unsub = media.subscribe(() => setCameraActive(media.cameraActive));
    return () => {
      unsub();
    };
  }, []);

  const handleNav = (id: NavSection) => {
    navigate(id);
    setMobileOpen(false);
  };

  const deployedCount =
    (models?.static.state === "deployed" ? 1 : 0) +
    (models?.dynamic.state === "deployed" ? 1 : 0);

  const navContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div className="space-y-6">
        {/* Brand */}
        <div className="flex items-center justify-between border-b border-white/[0.08] pb-4">
          <button
            type="button"
            onClick={() => handleNav("overview")}
            className="group flex items-center gap-2.5 text-left"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded border border-[#438CFF]/50 bg-[#438CFF]/15 font-mono text-xs font-bold text-[#438CFF]">
              SN
            </div>
            <div>
              <div className="font-display text-base font-bold tracking-tight text-[#F4F7FB]">
                SIGNOVA
              </div>
              <div className="font-mono text-[10px] uppercase tracking-widest text-[#8A97A8]">
                ISL · LOCAL v{systemStatus?.version ?? "0.1.0"}
              </div>
            </div>
          </button>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="rounded p-1 text-[#8A97A8] hover:text-[#F4F7FB] lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation Links */}
        <nav aria-label="Primary navigation" className="space-y-1">
          {NAV_SECTIONS.map((item) => {
            const Icon = NAV_ICONS[item.id];
            const active = page === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.id)}
                aria-current={active ? "page" : undefined}
                className={`group flex w-full items-center justify-between rounded-md border px-3 py-2.5 text-left text-sm transition-colors ${
                  active
                    ? "border-[#438CFF]/50 bg-[#438CFF]/12 text-[#F4F7FB]"
                    : "border-transparent text-[#8A97A8] hover:border-white/[0.06] hover:bg-[#171E29]/60 hover:text-[#F4F7FB]"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon
                    className={`h-4 w-4 ${
                      active ? "text-[#438CFF]" : "text-[#8A97A8] group-hover:text-[#F4F7FB]"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="font-medium">{item.label}</span>
                </span>
                <span
                  className={`font-mono text-[10px] ${
                    active ? "text-[#438CFF]" : "text-[#8A97A8]/60"
                  }`}
                >
                  {item.code}
                </span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* System Telemetry Footer */}
      <div className="space-y-3 border-t border-white/[0.08] pt-4">
        <div className="rounded-md border border-white/[0.08] bg-[#080B10] p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#8A97A8]">
              API NODE
            </span>
            <StatusBadge
              label={
                backendState === "online"
                  ? "ready"
                  : backendState === "checking"
                    ? "checking"
                    : "unavailable"
              }
              tone={
                backendState === "online"
                  ? "mint"
                  : backendState === "checking"
                    ? "accent"
                    : "danger"
              }
              pulse={backendState === "online"}
            />
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#8A97A8]">Models deployed</span>
            <span className="font-mono text-[#F4F7FB]">{deployedCount}/2</span>
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#8A97A8]">Camera lock</span>
            <span className={`font-mono ${cameraActive ? "text-[#63E6BE]" : "text-[#8A97A8]"}`}>
              {cameraActive ? media.activeOwner ?? "active" : "released"}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void refreshCore()}
            disabled={loadingCore}
            className="mt-1 flex w-full items-center justify-center gap-1.5 rounded border border-white/[0.08] bg-[#10151D] py-1.5 font-mono text-[11px] text-[#8A97A8] hover:border-white/20 hover:text-[#F4F7FB] disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${loadingCore ? "animate-spin" : ""}`} />
            Sync status
          </button>
        </div>

        <div className="flex items-center gap-2 px-1 text-[11px] text-[#8A97A8]">
          <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[#63E6BE]" aria-hidden="true" />
          <span>On-device landmarks · Zero frame upload</span>
        </div>
      </div>
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-[#080B10] text-[#F4F7FB]">
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded focus:bg-[#438CFF] focus:px-3 focus:py-2 focus:text-sm focus:font-semibold focus:text-[#080B10]"
        >
          Skip to main content
        </a>

        {/* Mobile Header */}
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-white/[0.08] bg-[#080B10]/95 px-4 py-3 backdrop-blur-sm lg:hidden">
          <button
            type="button"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation"
            className="rounded border border-white/[0.1] bg-[#10151D] p-2 text-[#F4F7FB]"
          >
            <Menu className="h-4 w-4" />
          </button>
          <span className="font-display text-base font-bold tracking-tight">SIGNOVA</span>
          <StatusBadge
            label={backendState === "online" ? "online" : backendState}
            tone={backendState === "online" ? "mint" : backendState === "checking" ? "accent" : "danger"}
          />
        </header>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="fixed inset-0 z-40 flex lg:hidden">
            <div
              className="fixed inset-0 bg-black/70"
              onClick={() => setMobileOpen(false)}
              aria-hidden="true"
            />
            <aside className="relative z-10 w-72 border-r border-white/[0.08] bg-[#10151D]">
              {navContent}
            </aside>
          </div>
        )}

        <div className="mx-auto flex min-h-screen max-w-[1680px]">
          {/* Desktop Sidebar */}
          <aside className="hidden w-64 shrink-0 border-r border-white/[0.08] bg-[#10151D] lg:block">
            <div className="sticky top-0 h-screen overflow-y-auto">{navContent}</div>
          </aside>

          {/* Main Content */}
          <main id="main-content" className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <div className="mx-auto max-w-6xl space-y-6">
              {backendState === "offline" && (
                <BackendOfflineBanner error={backendError} onRetry={() => void refreshCore()} />
              )}
              {children}
            </div>
          </main>
        </div>
      </div>
    </MotionConfig>
  );
}
