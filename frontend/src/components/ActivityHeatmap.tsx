import { useState } from "react";
import type { HeatmapCell } from "../api/intelligenceTypes";
import { fmtInr, fmtInt } from "../utils/format";

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const HOURS = Array.from({ length: 24 }, (_, i) => i);

/**
 * Interactive 7 × 24 day-of-week by hour transaction activity heatmap built
 * strictly from real DuckDB ledger aggregates.
 */
export function ActivityHeatmap({
  cells,
  maxCellTx,
  totalTransactions,
}: {
  cells: HeatmapCell[];
  maxCellTx: number;
  totalTransactions: number;
}) {
  const [hovered, setHovered] = useState<HeatmapCell | null>(null);

  if (!Array.isArray(cells) || totalTransactions === 0 || cells.length === 0) {
    return (
      <div className="flex h-44 items-center justify-center rounded-lg border border-dashed border-[#D5DBE4] bg-[#F8F9FB] text-xs text-[#697386]">
        No timestamped transactions recorded for this account.
      </div>
    );
  }

  const lookup = new Map<string, HeatmapCell>();
  for (const c of cells) {
    lookup.set(`${c.dow}-${c.hour}`, c);
  }

  const colorFor = (cnt: number) => {
    if (cnt <= 0 || maxCellTx <= 0) return "#F1F3F7";
    const ratio = cnt / maxCellTx;
    if (ratio >= 0.75) return "#1E3FA8";
    if (ratio >= 0.5) return "#315EFB";
    if (ratio >= 0.25) return "#7C9CF8";
    return "#C7D2FE";
  };

  return (
    <div className="space-y-2.5">
      <div className="overflow-x-auto">
        <div className="min-w-[580px]">
          <div className="mb-1 ml-10 grid grid-cols-24 gap-1 text-center text-[9px] text-[#8792A2]">
            {HOURS.map((h) => (
              <span key={h} className="mono">
                {h % 3 === 0 ? String(h).padStart(2, "0") : ""}
              </span>
            ))}
          </div>
          <div className="space-y-1">
            {DAYS.map((day, dow) => (
              <div key={day} className="flex items-center gap-1.5">
                <span className="w-8 shrink-0 text-[10px] font-medium text-[#697386]">{day}</span>
                <div className="grid flex-1 grid-cols-24 gap-1">
                  {HOURS.map((hr) => {
                    const cell = lookup.get(`${dow}-${hr}`) ?? {
                      dow,
                      hour: hr,
                      tx_cnt: 0,
                      total_amt: 0,
                    };
                    return (
                      <div
                        key={hr}
                        style={{ backgroundColor: colorFor(cell.tx_cnt) }}
                        onMouseEnter={() => setHovered(cell)}
                        onMouseLeave={() => setHovered(null)}
                        aria-label={`${day} ${String(hr).padStart(2, "0")}:00 — ${cell.tx_cnt} tx`}
                        className="h-5 rounded-[3px] transition-transform hover:scale-110 hover:ring-1 hover:ring-[#171923]"
                      />
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#697386]">
        <span className="mono">
          {hovered
            ? `${DAYS[hovered.dow]} ${String(hovered.hour).padStart(2, "0")}:00 · ${fmtInt(
                hovered.tx_cnt,
              )} tx · ${fmtInr(hovered.total_amt)}`
            : `${fmtInt(totalTransactions)} total tx · peak cell ${fmtInt(maxCellTx)} tx (hover any cell)`}
        </span>
        <div className="flex items-center gap-1 text-[10px]">
          <span>Less</span>
          {["#F1F3F7", "#C7D2FE", "#7C9CF8", "#315EFB", "#1E3FA8"].map((c) => (
            <span
              key={c}
              style={{ backgroundColor: c }}
              className="inline-block h-2.5 w-2.5 rounded-[2px]"
            />
          ))}
          <span>More</span>
        </div>
      </div>
    </div>
  );
}
