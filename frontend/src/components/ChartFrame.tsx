import type { ReactNode } from "react";

export function ChartFrame({
  title,
  subtitle,
  badge,
  height = 224,
  isEmpty = false,
  emptyText = "No data available for this visualization.",
  scaleMode,
  onScaleChange,
  footer,
  children,
}: {
  title: string;
  subtitle?: string;
  badge?: ReactNode;
  height?: number;
  isEmpty?: boolean;
  emptyText?: string;
  scaleMode?: "linear" | "log";
  onScaleChange?: (mode: "linear" | "log") => void;
  footer?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="mg-card flex min-w-0 flex-col p-5">
      <div className="mb-3.5 flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-[14px] font-semibold tracking-[-0.015em] text-[#171923]">
            {title}
          </h3>
          {subtitle && <p className="mt-0.5 text-[12px] text-[#697386]">{subtitle}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {scaleMode && onScaleChange && (
            <div
              className="inline-flex rounded-md border border-[#E8EBF0] bg-[#F3F5F8] p-0.5 text-[10.5px]"
              role="group"
              aria-label="Chart scale"
            >
              {(["linear", "log"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onScaleChange(m)}
                  className={`rounded-[5px] px-2.5 py-0.5 font-medium transition-all ${
                    scaleMode === m
                      ? "bg-white text-[#315EFB] shadow-xs"
                      : "text-[#697386] hover:text-[#171923]"
                  }`}
                >
                  {m === "log" ? "Log₁₀" : "Linear"}
                </button>
              ))}
            </div>
          )}
          {badge}
        </div>
      </div>

      {isEmpty ? (
        <div
          style={{ height }}
          className="flex items-center justify-center rounded-lg border border-dashed border-[#D5DBE4] bg-[#F8F9FB] px-4 text-center text-xs text-[#697386]"
        >
          {emptyText}
        </div>
      ) : (
        <div style={{ height }} className="w-full min-w-0">
          {children}
        </div>
      )}

      {footer && (
        <div className="mt-3 border-t border-[#E8EBF0] pt-2.5 text-[11px] text-[#697386]">
          {footer}
        </div>
      )}
    </section>
  );
}
