import { useState } from "react";
import { fmtInrCompact, fmtInr, fmtInt } from "../utils/format";

interface CpFlow {
  counterparty_id: string;
  tx_cnt: number;
  total_amt: number;
}

/**
 * Interactive 3-column SVG Sankey diagram displaying aggregate account inflows
 * (`Top Incoming CP_* -> Account`) and outflows (`Account -> Top Outgoing CP_*`).
 *
 * IMPORTANT: NFPC is a single-entry ledger — this diagram shows aggregate
 * inflows and outflows on the focal account and NEVER claims a specific inflow
 * counterparty funded a specific outflow counterparty directly.
 */
export function FlowSankey({
  accountId,
  inflows,
  outflows,
}: {
  accountId: string;
  inflows: CpFlow[];
  outflows: CpFlow[];
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const ins = inflows.slice(0, 6);
  const outs = outflows.slice(0, 6);

  if (ins.length === 0 && outs.length === 0) {
    return (
      <div className="flex h-52 items-center justify-center rounded-lg border border-dashed border-[#D5DBE4] bg-[#F8F9FB] text-xs text-[#697386]">
        No non-reversal incoming or outgoing counterparty flows available.
      </div>
    );
  }

  const W = 760;
  const H = 290;
  const padY = 26;
  const usableH = H - padY * 2;
  const gap = 8;

  const totIn = ins.reduce((acc, r) => acc + Math.max(0, Number(r.total_amt) || 0), 0) || 1;
  const totOut = outs.reduce((acc, r) => acc + Math.max(0, Number(r.total_amt) || 0), 0) || 1;

  const inAvail = usableH - Math.max(0, ins.length - 1) * gap;
  const outAvail = usableH - Math.max(0, outs.length - 1) * gap;

  let curY = padY;
  const leftNodes = ins.map((r) => {
    const val = Math.max(0, Number(r.total_amt) || 0);
    const h = Math.max(10, (val / totIn) * inAvail);
    const node = { ...r, y: curY, h, val };
    curY += h + gap;
    return node;
  });

  curY = padY;
  const rightNodes = outs.map((r) => {
    const val = Math.max(0, Number(r.total_amt) || 0);
    const h = Math.max(10, (val / totOut) * outAvail);
    const node = { ...r, y: curY, h, val };
    curY += h + gap;
    return node;
  });

  const midX = W / 2 - 14;
  const midW = 28;
  const midY = padY;
  const midH = usableH;
  const leftX = 148;
  const rightX = W - 148;
  const nodeW = 12;

  let midInY = midY;
  const inLinks = leftNodes.map((n) => {
    const mh = (n.val / totIn) * midH;
    const d = `M ${leftX + nodeW} ${n.y} C ${(leftX + midX) / 2} ${n.y}, ${(leftX + midX) / 2} ${midInY}, ${midX} ${midInY} L ${midX} ${midInY + mh} C ${(leftX + midX) / 2} ${midInY + mh}, ${(leftX + midX) / 2} ${n.y + n.h}, ${leftX + nodeW} ${n.y + n.h} Z`;
    midInY += mh;
    return { ...n, d };
  });

  let midOutY = midY;
  const outLinks = rightNodes.map((n) => {
    const mh = (n.val / totOut) * midH;
    const d = `M ${midX + midW} ${midOutY} C ${(midX + midW + rightX) / 2} ${midOutY}, ${(midX + midW + rightX) / 2} ${n.y}, ${rightX} ${n.y} L ${rightX} ${n.y + n.h} C ${(midX + midW + rightX) / 2} ${n.y + n.h}, ${(midX + midW + rightX) / 2} ${midOutY + mh}, ${midX + midW} ${midOutY + mh} Z`;
    midOutY += mh;
    return { ...n, d };
  });

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-[290px] w-full min-w-[600px]"
          role="img"
          aria-label={`Aggregate inflow and outflow Sankey for ${accountId}`}
        >
          <text x={leftX} y={14} textAnchor="end" fontSize="10" fontWeight="600" fill="#697386">
            TOP INCOMING CP_* ({fmtInrCompact(totIn)})
          </text>
          <text x={W / 2} y={14} textAnchor="middle" fontSize="10" fontWeight="700" fill="#171923">
            {accountId}
          </text>
          <text x={rightX} y={14} textAnchor="start" fontSize="10" fontWeight="600" fill="#697386">
            TOP OUTGOING CP_* ({fmtInrCompact(totOut)})
          </text>

          {inLinks.map((lnk) => {
            const key = `in-${lnk.counterparty_id}`;
            const active = hovered === key;
            return (
              <path
                key={key}
                d={lnk.d}
                fill="#315EFB"
                fillOpacity={hovered ? (active ? 0.52 : 0.1) : 0.28}
                onMouseEnter={() => {
                  setHovered(key);
                }}
                onMouseLeave={() => setHovered(null)}
                className="cursor-pointer transition-opacity duration-150"
              />
            );
          })}

          {outLinks.map((lnk) => {
            const key = `out-${lnk.counterparty_id}`;
            const active = hovered === key;
            return (
              <path
                key={key}
                d={lnk.d}
                fill="#64748B"
                fillOpacity={hovered ? (active ? 0.52 : 0.1) : 0.26}
                onMouseEnter={() => {
                  setHovered(key);
                }}
                onMouseLeave={() => setHovered(null)}
                className="cursor-pointer transition-opacity duration-150"
              />
            );
          })}

          {/* Center Account Bar */}
          <rect x={midX} y={midY} width={midW} height={midH} rx={4} fill="#171923" />

          {/* Left CP Nodes */}
          {leftNodes.map((n) => (
            <g key={`ln-${n.counterparty_id}`}>
              <rect x={leftX} y={n.y} width={nodeW} height={n.h} rx={2} fill="#315EFB" />
              <text
                x={leftX - 8}
                y={n.y + n.h / 2 - 1}
                textAnchor="end"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fill="#171923"
              >
                {n.counterparty_id}
              </text>
              <text
                x={leftX - 8}
                y={n.y + n.h / 2 + 10}
                textAnchor="end"
                fontSize="9"
                fill="#697386"
              >
                {fmtInrCompact(n.val)} · {fmtInt(n.tx_cnt)} tx
              </text>
            </g>
          ))}

          {/* Right CP Nodes */}
          {rightNodes.map((n) => (
            <g key={`rn-${n.counterparty_id}`}>
              <rect x={rightX} y={n.y} width={nodeW} height={n.h} rx={2} fill="#475569" />
              <text
                x={rightX + nodeW + 8}
                y={n.y + n.h / 2 - 1}
                textAnchor="start"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
                fill="#171923"
              >
                {n.counterparty_id}
              </text>
              <text
                x={rightX + nodeW + 8}
                y={n.y + n.h / 2 + 10}
                textAnchor="start"
                fontSize="9"
                fill="#697386"
              >
                {fmtInrCompact(n.val)} · {fmtInt(n.tx_cnt)} tx
              </text>
            </g>
          ))}
        </svg>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#697386]">
        <span>
          {hovered
            ? (() => {
                const isIn = hovered.startsWith("in-");
                const cid = hovered.slice(isIn ? 3 : 4);
                const row = (isIn ? ins : outs).find((x) => x.counterparty_id === cid);
                return row
                  ? `${isIn ? "Incoming from" : "Outgoing to"} ${row.counterparty_id}: ${fmtInr(
                      row.total_amt,
                    )} across ${fmtInt(row.tx_cnt)} tx`
                  : "";
              })()
            : "Hover any flow ribbon to inspect exact INR volume and transaction count."}
        </span>
        <span className="text-[10.5px] text-[#8792A2]">
          Aggregate account flows only — NOT direct CP → CP fund tracing.
        </span>
      </div>
    </div>
  );
}
