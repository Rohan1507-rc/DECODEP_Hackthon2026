import type { ReactNode } from "react";
import { Info } from "lucide-react";
import { Card as BaseCard, ErrorBlock, LoadingBlock, MetricCard } from "./ui";

export function Card({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
}) {
  return (
    <BaseCard className="p-5">
      <div className="mb-3.5">
        <h2 className="text-sm font-semibold text-[#181A1F]">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-[#767D89]">{subtitle}</p>}
      </div>
      {children}
    </BaseCard>
  );
}

export function StatCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return <MetricCard label={label} value={value} sublabel={sub} />;
}

export function NoticeBanner({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2.5 rounded-md border border-[#C9D9EC] bg-[#EEF3F9] px-4 py-3 text-xs leading-relaxed text-[#1D4E89]">
      <Info className="mt-0.5 h-4 w-4 shrink-0" />
      <div>{children}</div>
    </div>
  );
}

export function LoadingState({ label }: { label?: string }) {
  return <LoadingBlock label={label} />;
}

export function ErrorBanner({ message }: { message: string }) {
  return <ErrorBlock message={message} />;
}
