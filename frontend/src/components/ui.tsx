import { useEffect, type ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2, RefreshCw, ShieldAlert, X } from "lucide-react";
import type { ComponentState } from "../lib/types";

export type Tone = "accent" | "mint" | "warning" | "danger" | "neutral";

const TONE_CLASSES: Record<Tone, string> = {
  accent: "border-[#438CFF]/40 bg-[#438CFF]/12 text-[#7BB1FF]",
  mint: "border-[#63E6BE]/40 bg-[#63E6BE]/12 text-[#63E6BE]",
  warning: "border-[#F6C76A]/40 bg-[#F6C76A]/12 text-[#F6C76A]",
  danger: "border-[#FF626E]/40 bg-[#FF626E]/12 text-[#FF626E]",
  neutral: "border-white/15 bg-white/[0.04] text-[#8A97A8]",
};

export function stateToTone(state: ComponentState | string): Tone {
  switch (state) {
    case "ready":
    case "deployed":
    case "validated":
    case "accepted":
    case "succeeded":
    case "approved":
    case "open":
      return "mint";
    case "holding":
    case "moving":
    case "tracking":
    case "running":
    case "candidate":
    case "active":
      return "accent";
    case "untrained":
    case "degraded":
    case "not_configured":
    case "sdk_missing":
    case "uncertain":
    case "pending":
    case "unvalidated":
    case "reconnecting":
      return "warning";
    case "error":
    case "unavailable":
    case "load_error":
    case "rejected":
    case "failed":
    case "superseded":
      return "danger";
    default:
      return "neutral";
  }
}

export function StatusBadge({
  label,
  tone,
  pulse = false,
  className = "",
}: {
  label: string;
  tone?: Tone;
  pulse?: boolean;
  className?: string;
}) {
  const resolved = tone ?? stateToTone(label.toLowerCase());
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-medium uppercase tracking-wider ${TONE_CLASSES[resolved]} ${className}`}
    >
      <span
        aria-hidden="true"
        className={`h-1.5 w-1.5 rounded-full bg-current ${pulse ? "animate-pulse" : ""}`}
      />
      {label.replace(/_/g, " ")}
    </span>
  );
}

export function Panel({
  children,
  className = "",
  elevated = false,
  tactical = false,
}: {
  children: ReactNode;
  className?: string;
  elevated?: boolean;
  tactical?: boolean;
}) {
  return (
    <div
      className={`relative rounded-lg border border-white/[0.08] ${
        elevated ? "bg-[#171E29]" : "bg-[#10151D]"
      } ${className}`}
    >
      {tactical && (
        <>
          <span aria-hidden="true" className="pointer-events-none absolute left-0 top-0 h-2.5 w-2.5 border-l-2 border-t-2 border-[#438CFF]/70" />
          <span aria-hidden="true" className="pointer-events-none absolute right-0 top-0 h-2.5 w-2.5 border-r-2 border-t-2 border-[#438CFF]/70" />
          <span aria-hidden="true" className="pointer-events-none absolute bottom-0 left-0 h-2.5 w-2.5 border-b-2 border-l-2 border-[#438CFF]/70" />
          <span aria-hidden="true" className="pointer-events-none absolute bottom-0 right-0 h-2.5 w-2.5 border-b-2 border-r-2 border-[#438CFF]/70" />
        </>
      )}
      {children}
    </div>
  );
}

export function SectionHeader({
  code,
  title,
  subtitle,
  actions,
}: {
  code: string;
  title: string;
  subtitle: string;
  actions?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 border-b border-white/[0.08] pb-5 md:flex-row md:items-end md:justify-between">
      <div className="space-y-1">
        <p className="font-mono text-xs uppercase tracking-[0.18em] text-[#438CFF]">
          {code}
        </p>
        <h1 className="font-display text-2xl font-semibold tracking-tight text-[#F4F7FB] sm:text-3xl">
          {title}
        </h1>
        <p className="max-w-2xl text-sm text-[#8A97A8]">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function MetricReadout({
  label,
  value,
  unit,
  detail,
  tone = "neutral",
}: {
  label: string;
  value: string | number;
  unit?: string;
  detail?: string;
  tone?: Tone;
}) {
  const valueColor =
    tone === "mint"
      ? "text-[#63E6BE]"
      : tone === "accent"
        ? "text-[#438CFF]"
        : tone === "warning"
          ? "text-[#F6C76A]"
          : tone === "danger"
            ? "text-[#FF626E]"
            : "text-[#F4F7FB]";
  return (
    <div className="rounded-lg border border-white/[0.08] bg-[#10151D] px-4 py-3">
      <p className="font-mono text-[11px] uppercase tracking-wider text-[#8A97A8]">{label}</p>
      <div className="mt-1 flex items-baseline gap-1.5">
        <span className={`font-mono text-2xl font-semibold tabular-nums ${valueColor}`}>
          {value}
        </span>
        {unit && <span className="font-mono text-xs text-[#8A97A8]">{unit}</span>}
      </div>
      {detail && <p className="mt-1 text-xs text-[#8A97A8]">{detail}</p>}
    </div>
  );
}

export function Button({
  children,
  variant = "secondary",
  size = "md",
  className = "",
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "mint" | "danger" | "ghost";
  size?: "sm" | "md" | "lg";
}) {
  const variants = {
    primary:
      "bg-[#438CFF] text-[#080B10] font-semibold hover:bg-[#5B9BFF] border border-transparent",
    mint:
      "bg-[#63E6BE] text-[#080B10] font-semibold hover:bg-[#7BECCB] border border-transparent",
    secondary:
      "bg-[#171E29] text-[#F4F7FB] border border-white/[0.12] hover:border-white/25 hover:bg-[#1E2736]",
    danger:
      "bg-[#FF626E]/15 text-[#FF626E] border border-[#FF626E]/40 hover:bg-[#FF626E]/25",
    ghost:
      "bg-transparent text-[#8A97A8] border border-transparent hover:text-[#F4F7FB] hover:bg-white/[0.05]",
  };
  const sizes = {
    sm: "px-2.5 py-1.5 text-xs",
    md: "px-3.5 py-2 text-sm",
    lg: "px-5 py-2.5 text-sm",
  };
  return (
    <button
      {...rest}
      className={`inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${variants[variant]} ${sizes[size]} ${className}`}
    >
      {children}
    </button>
  );
}

export function AlertBanner({
  tone = "info",
  title,
  message,
  action,
  className = "",
}: {
  tone?: "info" | "warning" | "danger" | "mint";
  title?: string;
  message: string;
  action?: ReactNode;
  className?: string;
}) {
  const styles = {
    info: "border-[#438CFF]/35 bg-[#438CFF]/10 text-[#D9E8FF]",
    warning: "border-[#F6C76A]/35 bg-[#F6C76A]/10 text-[#FCE4B3]",
    danger: "border-[#FF626E]/40 bg-[#FF626E]/10 text-[#FFD0D4]",
    mint: "border-[#63E6BE]/35 bg-[#63E6BE]/10 text-[#D3FAEE]",
  };
  const Icon =
    tone === "danger"
      ? ShieldAlert
      : tone === "warning"
        ? AlertTriangle
        : tone === "mint"
          ? CheckCircle2
          : Info;
  return (
    <div
      role={tone === "danger" || tone === "warning" ? "alert" : "status"}
      className={`flex flex-col gap-2 rounded-lg border px-4 py-3 text-sm sm:flex-row sm:items-center sm:justify-between ${styles[tone]} ${className}`}
    >
      <div className="flex items-start gap-2.5">
        <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
        <div>
          {title && <p className="font-medium">{title}</p>}
          <p className="text-xs leading-relaxed opacity-90">{message}</p>
        </div>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-white/[0.12] bg-[#10151D]/60 px-6 py-10 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-white/[0.1] bg-[#171E29] text-[#8A97A8]">
        <Icon className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="mt-3 font-display text-base font-medium text-[#F4F7FB]">{title}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-[#8A97A8]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function LoadingPanel({ label = "Loading data…" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 rounded-lg border border-white/[0.08] bg-[#10151D] py-10 text-sm text-[#8A97A8]">
      <Loader2 className="h-4 w-4 animate-spin text-[#438CFF]" aria-hidden="true" />
      <span className="font-mono text-xs">{label}</span>
    </div>
  );
}

export function BackendOfflineBanner({
  error,
  onRetry,
}: {
  error: string | null;
  onRetry: () => void;
}) {
  return (
    <AlertBanner
      tone="danger"
      title="Backend Service Unavailable"
      message={
        error ||
        "Cannot connect to the SIGNOVA FastAPI backend on 127.0.0.1:8000. Run scripts\\run_backend.ps1 to enable live inference, training, speech transcription, and persistence."
      }
      action={
        <Button size="sm" variant="danger" onClick={onRetry}>
          <RefreshCw className="h-3.5 w-3.5" />
          Retry connection
        </Button>
      }
    />
  );
}

export function Modal({
  open,
  onClose,
  title,
  subtitle,
  children,
  maxWidth = "max-w-xl",
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: ReactNode;
  maxWidth?: string;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="modal-title"
      onClick={onClose}
    >
      <div
        className={`w-full ${maxWidth} max-h-[90vh] overflow-y-auto rounded-lg border border-white/[0.12] bg-[#10151D] p-5 shadow-2xl`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-3">
          <div>
            <h2 id="modal-title" className="font-display text-lg font-semibold text-[#F4F7FB]">
              {title}
            </h2>
            {subtitle && <p className="mt-0.5 text-xs text-[#8A97A8]">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded p-1 text-[#8A97A8] hover:bg-white/[0.06] hover:text-[#F4F7FB]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="mt-4">{children}</div>
      </div>
    </div>
  );
}
