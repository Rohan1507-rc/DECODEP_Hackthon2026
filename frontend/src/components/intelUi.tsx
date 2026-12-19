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
      <div className="mb-4">
        <h2 className="text-[14px] font-semibold tracking-[-0.015em] text-[#171923]">{title}</h2>
        {subtitle && <p className="mt-0.5 text-[12px] text-[#697386]">{subtitle}</p>}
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
    <div className="flex items-start gap-2.5 rounded-[10px] border border-[#C7D2FE] bg-[#EEF2FF]/80 px-4 py-3 text-xs leading-relaxed text-[#2448D8]">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#315EFB]" />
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
