import type { ReactNode } from "react";
import { AlertCircle, Inbox } from "lucide-react";
import type { CaseStatus, PredictionSource } from "../api/types";
import { fmtScore } from "../utils/format";

export function Card({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return <section className={`mg-card ${className}`}>{children}</section>;
}

export function MetricCard({
  label,
  value,
  sublabel,
  badge,
}: {
  label: string;
  value: string;
  sublabel?: string;
  badge?: string;
}) {
  return (
    <div className="mg-card px-4 py-4 transition-colors duration-150 hover:border-[#D5DBE4]">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#697386]">
          {label}
        </p>
        {badge && (
          <span className="rounded-full border border-[#E8EBF0] bg-[#F8F9FB] px-2 py-0.5 text-[10px] font-medium text-[#697386]">
            {badge}
          </span>
        )}
      </div>
      <p className="mono mt-2 text-[22px] font-semibold leading-tight tracking-[-0.02em] text-[#171923]">
        {value}
      </p>
      {sublabel && <p className="mt-1.5 text-[11.5px] leading-snug text-[#8792A2]">{sublabel}</p>}
    </div>
  );
}

export function ScoreBadge({ score }: { score: number | null }) {
  if (score === null) {
    return (
      <span className="mono rounded-md border border-[#E8EBF0] bg-[#F8F9FB] px-2 py-0.5 text-xs text-[#8792A2]">
        n/a
      </span>
    );
  }
  const style =
    score >= 0.8
      ? "border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]"
      : score >= 0.5
        ? "border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]"
        : "border-[#E8EBF0] bg-[#F3F5F8] text-[#475569]";
  return (
    <span className={`mono inline-flex rounded-md border px-2 py-0.5 text-xs font-medium ${style}`}>
      {fmtScore(score)}
    </span>
  );
}

export function SourceBadge({ source }: { source: PredictionSource | null }) {
  if (!source) return <span className="text-xs text-[#8792A2]">—</span>;
  if (source === "cv_oof") {
    return (
      <span className="mono inline-flex rounded-md border border-[#C7D2FE] bg-[#EEF2FF] px-2 py-0.5 text-[10.5px] font-medium text-[#4338CA]">
        cv_oof
      </span>
    );
  }
  return (
    <span className="mono inline-flex rounded-md border border-[#BFDBFE] bg-[#EFF6FF] px-2 py-0.5 text-[10.5px] font-medium text-[#315EFB]">
      frozen_baseline_v1
    </span>
  );
}

export function CaseStatusBadge({ status }: { status: CaseStatus }) {
  const styles: Record<CaseStatus, string> = {
    open: "border-[#E8EBF0] bg-[#F3F5F8] text-[#475569]",
    under_review: "border-[#BFDBFE] bg-[#EFF6FF] text-[#315EFB]",
    escalated: "border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]",
    insufficient_evidence: "border-[#FDE68A] bg-[#FFFBEB] text-[#B45309]",
    cleared: "border-[#A7F3D0] bg-[#ECFDF5] text-[#0D7A5F]",
  };
  const labels: Record<CaseStatus, string> = {
    open: "Open",
    under_review: "Under Investigation",
    escalated: "Escalated for Review",
    insufficient_evidence: "Insufficient Evidence",
    cleared: "Closed — No Further Action",
  };
  return (
    <span
      className={`inline-flex rounded-md border px-2 py-0.5 text-[11px] font-medium ${styles[status]}`}
    >
      {labels[status]}
    </span>
  );
}

export function FactTag({ type }: { type: "measured" | "interpretation" }) {
  return type === "measured" ? (
    <span className="rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#0D7A5F]">
      Measured Fact
    </span>
  ) : (
    <span className="rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#B45309]">
      Interpretation
    </span>
  );
}

export function LoadingBlock({ label = "Loading data…" }: { label?: string }) {
  return (
    <div
      className="mg-card flex flex-col items-center justify-center gap-3 px-6 py-12 text-center"
      role="status"
      aria-live="polite"
    >
      <div className="flex w-full max-w-xs flex-col gap-2">
        <div className="mg-skeleton h-2.5 w-3/4 self-center" />
        <div className="mg-skeleton h-2.5 w-1/2 self-center" />
      </div>
      <p className="text-xs font-medium text-[#697386]">{label}</p>
    </div>
  );
}

export function ErrorBlock({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex items-start justify-between gap-4 rounded-[10px] border border-[#FECDD3] bg-[#FFF1F2] p-4 text-sm text-[#BE123C]">
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <p className="font-semibold">Unable to load data</p>
          <p className="mt-0.5 text-xs text-[#9F1239]">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="rounded-md border border-[#FECDD3] bg-white px-3 py-1 text-xs font-medium text-[#BE123C] transition-colors hover:bg-[#FFE4E6]"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-[10px] border border-dashed border-[#D5DBE4] bg-white px-6 py-12 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-full bg-[#F3F5F8]">
        <Inbox className="h-5 w-5 text-[#697386]" />
      </div>
      <p className="mt-3 text-sm font-semibold text-[#171923]">{title}</p>
      <p className="mt-1 max-w-md text-xs text-[#697386]">{description}</p>
    </div>
  );
}
