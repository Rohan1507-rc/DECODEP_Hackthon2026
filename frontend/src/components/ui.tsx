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
  return (
    <section
      className={`rounded-md border border-[#E5E3DE] bg-white ${className}`}
    >
      {children}
    </section>
  );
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
    <div className="rounded-md border border-[#E5E3DE] bg-white px-4 py-3.5">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[11px] font-medium uppercase tracking-wide text-[#555B66]">
          {label}
        </p>
        {badge && (
          <span className="rounded border border-[#E5E3DE] bg-[#F7F6F3] px-1.5 py-0.5 text-[10px] font-medium text-[#555B66]">
            {badge}
          </span>
        )}
      </div>
      <p className="mono mt-1.5 text-xl font-semibold text-[#181A1F]">{value}</p>
      {sublabel && <p className="mt-1 text-xs text-[#767D89]">{sublabel}</p>}
    </div>
  );
}

export function ScoreBadge({ score }: { score: number | null }) {
  if (score === null) {
    return (
      <span className="mono rounded border border-[#E5E3DE] bg-[#F7F6F3] px-2 py-0.5 text-xs text-[#767D89]">
        n/a
      </span>
    );
  }
  const style =
    score >= 0.8
      ? "border-[#E9C4C4] bg-[#FDF2F2] text-[#9B2C2C]"
      : score >= 0.5
        ? "border-[#F1D8A6] bg-[#FFFBEB] text-[#92400E]"
        : "border-[#DCE1E8] bg-[#F4F6F9] text-[#334155]";
  return (
    <span className={`mono inline-flex rounded border px-2 py-0.5 text-xs font-medium ${style}`}>
      {fmtScore(score)}
    </span>
  );
}

export function SourceBadge({ source }: { source: PredictionSource | null }) {
  if (!source) return <span className="text-xs text-[#767D89]">—</span>;
  if (source === "cv_oof") {
    return (
      <span className="inline-flex rounded border border-[#D4D6F5] bg-[#EEF2FF] px-1.5 py-0.5 text-[11px] font-medium text-[#3730A3]">
        cv_oof
      </span>
    );
  }
  return (
    <span className="inline-flex rounded border border-[#C9D9EC] bg-[#EEF3F9] px-1.5 py-0.5 text-[11px] font-medium text-[#1D4E89]">
      frozen_baseline_v1
    </span>
  );
}

export function CaseStatusBadge({ status }: { status: CaseStatus }) {
  const styles: Record<CaseStatus, string> = {
    open: "border-[#DCE1E8] bg-[#F4F6F9] text-[#334155]",
    under_review: "border-[#C9D9EC] bg-[#EEF3F9] text-[#1D4E89]",
    escalated: "border-[#E9C4C4] bg-[#FDF2F2] text-[#9B2C2C]",
    cleared: "border-[#C6E6D0] bg-[#F0FDF4] text-[#166534]",
  };
  const labels: Record<CaseStatus, string> = {
    open: "Open",
    under_review: "Under Review",
    escalated: "Escalated",
    cleared: "Cleared",
  };
  return (
    <span className={`inline-flex rounded border px-2 py-0.5 text-[11px] font-medium ${styles[status]}`}>
      {labels[status]}
    </span>
  );
}

export function FactTag({ type }: { type: "measured" | "interpretation" }) {
  return type === "measured" ? (
    <span className="rounded border border-[#C6E6D0] bg-[#F0FDF4] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#166534]">
      Measured Fact
    </span>
  ) : (
    <span className="rounded border border-[#F1D8A6] bg-[#FFFBEB] px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#92400E]">
      Interpretation
    </span>
  );
}

export function LoadingBlock({ label = "Loading data…" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center rounded-md border border-[#E5E3DE] bg-white py-14 text-sm text-[#555B66]">
      {label}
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
    <div className="flex items-start justify-between gap-4 rounded-md border border-[#E9C4C4] bg-[#FDF2F2] p-4 text-sm text-[#9B2C2C]">
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <p className="font-medium">Unable to load data</p>
          <p className="mt-0.5 text-xs text-[#7F2424]">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="rounded border border-[#E9C4C4] bg-white px-2.5 py-1 text-xs font-medium text-[#9B2C2C] hover:bg-[#FCE8E8]"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-[#D6D3CC] bg-white px-6 py-12 text-center">
      <Inbox className="h-6 w-6 text-[#767D89]" />
      <p className="mt-2.5 text-sm font-medium text-[#181A1F]">{title}</p>
      <p className="mt-1 max-w-md text-xs text-[#555B66]">{description}</p>
    </div>
  );
}
