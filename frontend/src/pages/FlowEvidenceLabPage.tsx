import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { intelligenceApi } from "../api/intelligenceClient";
import type {
  AccountFlowResponse,
  AccountHeatmapResponse,
  AccountIntelligenceResponse,
  AccountTimelineResponse,
  EvidenceType,
} from "../api/intelligenceTypes";
import { ActivityHeatmap } from "../components/ActivityHeatmap";
import { ChartFrame } from "../components/ChartFrame";
import { FlowSankey } from "../components/FlowSankey";
import { GlossaryTip } from "../components/GlossaryTip";
import { Card, ErrorBanner, LoadingState, NoticeBanner } from "../components/intelUi";
import { sanitizeSeries } from "../utils/chartData";
import { fmtInr, fmtInrCompact } from "../utils/format";

const EVIDENCE_TYPES: EvidenceType[] = [
  "OBSERVED_FACT",
  "COMPUTED_INDICATOR",
  "MODEL_OUTPUT",
  "ANALYTICAL_INTERPRETATION",
  "DATA_QUALITY_WARNING",
];

const BADGE_STYLE: Record<EvidenceType, string> = {
  OBSERVED_FACT: "bg-[#ECFDF5] text-[#0D7A5F] border-[#A7F3D0]",
  COMPUTED_INDICATOR: "bg-[#EEF2FF] text-[#315EFB] border-[#C7D2FE]",
  MODEL_OUTPUT: "bg-[#F5F3FF] text-[#5B21B6] border-[#DDD6FE]",
  ANALYTICAL_INTERPRETATION: "bg-[#F8F9FB] text-[#444A54] border-[#DCD8CF]",
  DATA_QUALITY_WARNING: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
};

export function FlowEvidenceLabPage({
  accountId,
  onChangeAccount,
}: {
  accountId: string;
  onChangeAccount: (id: string) => void;
}) {
  const [draftId, setDraftId] = useState(accountId);
  const [tab, setTab] = useState<"flow" | "evidence" | "timeline">("flow");
  const [windowHours, setWindowHours] = useState(24);
  const [evFilter, setEvFilter] = useState<EvidenceType | "ALL">("ALL");

  const [intel, setIntel] = useState<AccountIntelligenceResponse | null>(null);
  const [flow, setFlow] = useState<AccountFlowResponse | null>(null);
  const [timeline, setTimeline] = useState<AccountTimelineResponse | null>(null);
  const [heatmap, setHeatmap] = useState<AccountHeatmapResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraftId(accountId);
  }, [accountId]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([
      intelligenceApi.accountIntelligence(accountId, true),
      intelligenceApi.accountFlow(accountId, windowHours, 20),
      intelligenceApi.accountTimeline(accountId, 50),
      intelligenceApi.accountHeatmap(accountId).catch(() => null),
    ])
      .then(([iRes, fRes, tRes, hRes]) => {
        if (!active) return;
        setIntel(iRes);
        setFlow(fRes);
        setTimeline(tRes);
        setHeatmap(hRes);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : "Failed to load intelligence.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [accountId, windowHours]);

  const filteredEvidence =
    intel?.explanation_v2.items.filter(
      (it) => evFilter === "ALL" || it.evidence_type === evFilter,
    ) ?? [];

  return (
    <div className="space-y-6">
      <Card
        title="Flow, Evidence & Timeline Workbench"
        subtitle="Inspect traceable pass-through proximity, explain_v2 provenance, and grouped occlusion"
      >
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={draftId}
            onChange={(e) => setDraftId(e.target.value)}
            placeholder="ACCT_044172"
            className="mono rounded border border-[#E8EBF0] px-2.5 py-1.5"
          />
          <button
            type="button"
            onClick={() => onChangeAccount(draftId.trim())}
            className="rounded border border-[#315EFB] bg-[#315EFB] px-3 py-1.5 font-medium text-white"
          >
            Inspect Account
          </button>
          <select
            value={windowHours}
            onChange={(e) => setWindowHours(Number(e.target.value))}
            aria-label="Pass-through match window"
            className="rounded border border-[#E8EBF0] px-2 py-1.5"
          >
            <option value={1}>Match window: 1h</option>
            <option value={24}>Match window: 24h</option>
            <option value={168}>Match window: 7d (168h)</option>
          </select>
          <div className="ml-auto flex gap-2">
            {(["md", "json", "csv"] as const).map((fmt) => (
              <a
                key={fmt}
                href={intelligenceApi.accountExportUrl(accountId, fmt)}
                className="rounded border border-[#E8EBF0] bg-[#F8F9FB] px-2.5 py-1.5 font-medium text-[#315EFB] hover:bg-[#EEF2FF]"
              >
                Export {fmt.toUpperCase()}
              </a>
            ))}
          </div>
        </div>

        <div className="mt-4 flex gap-2 border-b border-[#E8EBF0]">
          {(
            [
              ["flow", "Transaction Flow Explorer"],
              ["evidence", "Evidence & Occlusion"],
              ["timeline", "Evidence Timeline"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`border-b-2 px-3 py-2 text-xs font-medium ${
                tab === id
                  ? "border-[#315EFB] text-[#315EFB]"
                  : "border-transparent text-[#697386] hover:text-[#171923]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </Card>

      {error && <ErrorBanner message={error} />}
      {loading && <LoadingState label={`Loading intelligence for ${accountId}…`} />}

      {!loading && !error && intel && flow && tab === "flow" && (
        <div className="space-y-6">
          <NoticeBanner>
            {flow.disclaimer} <GlossaryTip id="pass-through" />
          </NoticeBanner>

          <Card
            title="Aggregate Inflow / Outflow Sankey Diagram"
            subtitle="Top non-reversal incoming counterparties → account → top outgoing counterparties"
          >
            <FlowSankey
              accountId={flow.account_id}
              inflows={flow.top_inflow_counterparties}
              outflows={flow.top_outflow_counterparties}
            />
          </Card>

          {heatmap && (
            <Card
              title="Transaction Activity Heatmap (Day × Hour)"
              subtitle={heatmap.note}
            >
              <ActivityHeatmap
                cells={heatmap.cells}
                maxCellTx={heatmap.max_cell_tx}
                totalTransactions={heatmap.total_transactions}
              />
            </Card>
          )}

          <ChartFrame
            title="Monthly Incoming vs Outgoing Cashflow"
            subtitle="Non-reversal ledger totals (INR)"
            height={264}
            isEmpty={flow.monthly_cashflow.length === 0}
            emptyText="Zero transactions recorded for this account."
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sanitizeSeries(flow.monthly_cashflow, ["inflow_amt", "outflow_amt"])}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
                <XAxis dataKey="month" tick={{ fontSize: 10, fill: "#697386" }} />
                <YAxis tick={{ fontSize: 10, fill: "#697386" }} tickFormatter={fmtInrCompact} />
                <Tooltip
                  formatter={(v: number, name: string) => [fmtInr(v), name]}
                  contentStyle={{ borderColor: "#E8EBF0", fontSize: 11, borderRadius: 6 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="inflow_amt" name="Inflow (INR)" fill="#315EFB" radius={[2, 2, 0, 0]} />
                <Bar dataKey="outflow_amt" name="Outflow (INR)" fill="#94A3B8" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartFrame>

          <Card
            title={`Nearest-Prior-Credit Proximity Pairs (${flow.match_window_hours}h window)`}
            subtitle="Strictly prior credit -> debit pairing (NOT proof of direct fund tracing)"
          >
            {flow.proximity_pairs.length === 0 ? (
              <p className="py-4 text-sm text-[#8792A2]">
                No qualifying proximity pairings within {flow.match_window_hours}h.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#E8EBF0] text-[#697386]">
                      <th className="py-2 pr-2">Credit TX</th>
                      <th className="py-2 pr-2">Credit CP</th>
                      <th className="py-2 pr-2">Debit TX</th>
                      <th className="py-2 pr-2">Debit CP</th>
                      <th className="py-2 pr-2 text-right">Gap (min)</th>
                      <th className="py-2 text-right">Matched Proxy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E8EBF0]">
                    {flow.proximity_pairs.map((ev) => (
                      <tr key={`${ev.credit_tx_id}-${ev.debit_tx_id}`}>
                        <td className="mono py-1.5 pr-2 text-[11px]">{ev.credit_tx_id}</td>
                        <td className="mono py-1.5 pr-2 text-[11px] text-[#697386]">
                          {ev.credit_counterparty_id}
                        </td>
                        <td className="mono py-1.5 pr-2 text-[11px]">{ev.debit_tx_id}</td>
                        <td className="mono py-1.5 pr-2 text-[11px] text-[#697386]">
                          {ev.debit_counterparty_id}
                        </td>
                        <td className="mono py-1.5 pr-2 text-right">{ev.holding_time_min}</td>
                        <td className="mono py-1.5 text-right">{fmtInr(ev.matched_proxy_amt)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </div>
      )}

      {!loading && !error && intel && tab === "evidence" && (
        <div className="space-y-6">
          {intel.occlusion_attribution && (
            <ChartFrame
              title="Grouped Feature-Occlusion Sensitivity"
              subtitle={`${intel.occlusion_attribution.score_label} · base=${intel.occlusion_attribution.base_score.toFixed(4)} · ${intel.model_output.prediction_source ?? "unknown"}`}
              height={264}
              isEmpty={intel.occlusion_attribution.groups.length === 0}
              footer={
                <span>
                  {intel.occlusion_attribution.disclaimer} <GlossaryTip id="occlusion" />{" "}
                  <GlossaryTip id="uncalibrated" />
                </span>
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={sanitizeSeries(intel.occlusion_attribution.groups, ["score_delta"])}
                  layout="vertical"
                  margin={{ left: 16, right: 20, top: 4, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
                  <XAxis
                    type="number"
                    tick={{ fontSize: 10, fill: "#697386" }}
                    tickFormatter={(v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`}
                  />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={185}
                    tick={{ fontSize: 10, fill: "#171923" }}
                  />
                  <ReferenceLine x={0} stroke="#697386" />
                  <Tooltip
                    formatter={(v: number) => [
                      `${v >= 0 ? "+" : ""}${v.toFixed(5)}`,
                      "Score Δ (base − occluded)",
                    ]}
                    contentStyle={{ borderColor: "#E8EBF0", fontSize: 11, borderRadius: 6 }}
                  />
                  <Bar dataKey="score_delta" name="Score Delta" radius={[0, 2, 2, 0]}>
                    {intel.occlusion_attribution.groups.map((g) => (
                      <Cell
                        key={g.group}
                        fill={g.score_delta >= 0 ? "#315EFB" : "#94A3B8"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartFrame>
          )}

          <Card
            title={`Provenance-Tagged Evidence (${filteredEvidence.length})`}
            subtitle="Deterministic SHA-256 EV_* identifiers across explain_v2 taxonomy"
          >
            <div className="mb-3 flex flex-wrap gap-1.5 text-[11px]">
              {(["ALL", ...EVIDENCE_TYPES] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setEvFilter(t)}
                  className={`rounded border px-2 py-1 font-medium ${
                    evFilter === t
                      ? "border-[#315EFB] bg-[#EEF2FF] text-[#315EFB]"
                      : "border-[#E8EBF0] bg-white text-[#697386]"
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
            <div className="space-y-2.5">
              {filteredEvidence.map((ev) => (
                <div
                  key={ev.evidence_id}
                  className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-[#171923]">{ev.title}</span>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${BADGE_STYLE[ev.evidence_type]}`}
                    >
                      {ev.evidence_type}
                    </span>
                  </div>
                  <p className="mt-1 text-[#3E434D]">{ev.description}</p>
                  {ev.source_tx_ids.length > 0 && (
                    <p className="mono mt-1 text-[10px] text-[#697386]">
                      TXs: {ev.source_tx_ids.slice(0, 8).join(", ")}
                    </p>
                  )}
                  <p className="mt-1 text-[11px] italic text-[#8792A2]">{ev.limitation}</p>
                  <p className="mono mt-1 text-[10px] text-[#8792A2]">
                    {ev.evidence_id} · {ev.method} · {ev.data_source}
                  </p>
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}

      {!loading && !error && timeline && tab === "timeline" && (
        <Card
          title={`Chronological Evidence Timeline (${timeline.events.length})`}
          subtitle="Ledger events, pass-through proximity pairings, and analytical findings"
        >
          {timeline.events.length === 0 ? (
            <p className="py-6 text-center text-sm text-[#8792A2]">No timeline events found.</p>
          ) : (
            <ol className="space-y-2 border-l-2 border-[#E8EBF0] pl-4 text-xs">
              {timeline.events.map((ev, i) => (
                <li key={`${ev.timestamp}-${i}`} className="relative">
                  <div className="rounded border border-[#E8EBF0] bg-white p-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="mono text-[11px] text-[#8792A2]">{ev.timestamp}</span>
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${BADGE_STYLE[ev.evidence_type]}`}
                      >
                        {ev.evidence_type}
                      </span>
                    </div>
                    <p className="mt-1 font-semibold text-[#171923]">{ev.title}</p>
                    <p className="text-[#697386]">{ev.detail}</p>
                    <p className="mono mt-1 text-[10px] text-[#8792A2]">
                      {ev.provenance}
                      {ev.source_tx_ids.length > 0
                        ? ` · ${ev.source_tx_ids.join(", ")}`
                        : ""}
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          )}
        </Card>
      )}
    </div>
  );
}
