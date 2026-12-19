import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { intelligenceApi } from "../api/intelligenceClient";
import type {
  AccountFlowResponse,
  AccountIntelligenceResponse,
  AccountTimelineResponse,
  EvidenceType,
} from "../api/intelligenceTypes";
import { Card, ErrorBanner, LoadingState, NoticeBanner } from "../components/intelUi";
import { fmtInr } from "../utils/format";

const EVIDENCE_TYPES: EvidenceType[] = [
  "OBSERVED_FACT",
  "COMPUTED_INDICATOR",
  "MODEL_OUTPUT",
  "ANALYTICAL_INTERPRETATION",
  "DATA_QUALITY_WARNING",
];

const BADGE_STYLE: Record<EvidenceType, string> = {
  OBSERVED_FACT: "bg-[#F0FDF4] text-[#166534] border-[#C6E6D0]",
  COMPUTED_INDICATOR: "bg-[#EEF3F9] text-[#1D4E89] border-[#C8D8EC]",
  MODEL_OUTPUT: "bg-[#F5F3FF] text-[#5B21B6] border-[#DDD6FE]",
  ANALYTICAL_INTERPRETATION: "bg-[#F7F6F3] text-[#444A54] border-[#DCD8CF]",
  DATA_QUALITY_WARNING: "bg-[#FFFBEB] text-[#92400E] border-[#F1D8A6]",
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
    ])
      .then(([iRes, fRes, tRes]) => {
        if (!active) return;
        setIntel(iRes);
        setFlow(fRes);
        setTimeline(tRes);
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
            className="mono rounded border border-[#E5E3DE] px-2.5 py-1.5"
          />
          <button
            type="button"
            onClick={() => onChangeAccount(draftId.trim())}
            className="rounded border border-[#1D4E89] bg-[#1D4E89] px-3 py-1.5 font-medium text-white"
          >
            Inspect Account
          </button>
          <select
            value={windowHours}
            onChange={(e) => setWindowHours(Number(e.target.value))}
            aria-label="Pass-through match window"
            className="rounded border border-[#E5E3DE] px-2 py-1.5"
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
                className="rounded border border-[#E5E3DE] bg-[#F7F6F3] px-2.5 py-1.5 font-medium text-[#1D4E89] hover:bg-[#EEF3F9]"
              >
                Export {fmt.toUpperCase()}
              </a>
            ))}
          </div>
        </div>

        <div className="mt-4 flex gap-2 border-b border-[#E5E3DE]">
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
                  ? "border-[#1D4E89] text-[#1D4E89]"
                  : "border-transparent text-[#555B66] hover:text-[#181A1F]"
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
          <NoticeBanner>{flow.disclaimer}</NoticeBanner>

          <Card
            title="Monthly Incoming vs Outgoing Cashflow"
            subtitle="Non-reversal ledger totals (INR)"
          >
            {flow.monthly_cashflow.length === 0 ? (
              <p className="py-6 text-center text-sm text-[#767D89]">
                Zero transactions recorded for this account.
              </p>
            ) : (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={flow.monthly_cashflow}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E3DE" />
                    <XAxis dataKey="month" tick={{ fontSize: 10, fill: "#555B66" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#555B66" }} />
                    <Tooltip />
                    <Bar dataKey="inflow_amt" name="Inflow" fill="#1D4E89" />
                    <Bar dataKey="outflow_amt" name="Outflow" fill="#8C99AB" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </Card>

          <Card
            title={`Nearest-Prior-Credit Proximity Pairs (${flow.match_window_hours}h window)`}
            subtitle="Strictly prior credit -> debit pairing (NOT proof of direct fund tracing)"
          >
            {flow.proximity_pairs.length === 0 ? (
              <p className="py-4 text-sm text-[#767D89]">
                No qualifying proximity pairings within {flow.match_window_hours}h.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#E5E3DE] text-[#555B66]">
                      <th className="py-2 pr-2">Credit TX</th>
                      <th className="py-2 pr-2">Credit CP</th>
                      <th className="py-2 pr-2">Debit TX</th>
                      <th className="py-2 pr-2">Debit CP</th>
                      <th className="py-2 pr-2 text-right">Gap (min)</th>
                      <th className="py-2 text-right">Matched Proxy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFECE6]">
                    {flow.proximity_pairs.map((ev) => (
                      <tr key={`${ev.credit_tx_id}-${ev.debit_tx_id}`}>
                        <td className="mono py-1.5 pr-2 text-[11px]">{ev.credit_tx_id}</td>
                        <td className="mono py-1.5 pr-2 text-[11px] text-[#555B66]">
                          {ev.credit_counterparty_id}
                        </td>
                        <td className="mono py-1.5 pr-2 text-[11px]">{ev.debit_tx_id}</td>
                        <td className="mono py-1.5 pr-2 text-[11px] text-[#555B66]">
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
            <Card
              title="Grouped Feature-Occlusion Sensitivity"
              subtitle={`${intel.occlusion_attribution.score_label} · base=${intel.occlusion_attribution.base_score.toFixed(4)} · ${intel.model_output.prediction_source ?? "unknown"}`}
            >
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={intel.occlusion_attribution.groups}
                    layout="vertical"
                    margin={{ left: 140 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E3DE" />
                    <XAxis type="number" tick={{ fontSize: 10, fill: "#555B66" }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      width={135}
                      tick={{ fontSize: 10, fill: "#181A1F" }}
                    />
                    <ReferenceLine x={0} stroke="#555B66" />
                    <Tooltip />
                    <Bar dataKey="score_delta" name="Score Delta">
                      {intel.occlusion_attribution.groups.map((g) => (
                        <Cell
                          key={g.group}
                          fill={g.score_delta >= 0 ? "#1D4E89" : "#8C99AB"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-[11px] text-[#767D89]">
                {intel.occlusion_attribution.disclaimer}
              </p>
            </Card>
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
                      ? "border-[#1D4E89] bg-[#EEF3F9] text-[#1D4E89]"
                      : "border-[#E5E3DE] bg-white text-[#555B66]"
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
                  className="rounded border border-[#E5E3DE] bg-[#FAF9F6] p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-[#181A1F]">{ev.title}</span>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${BADGE_STYLE[ev.evidence_type]}`}
                    >
                      {ev.evidence_type}
                    </span>
                  </div>
                  <p className="mt-1 text-[#3E434D]">{ev.description}</p>
                  {ev.source_tx_ids.length > 0 && (
                    <p className="mono mt-1 text-[10px] text-[#555B66]">
                      TXs: {ev.source_tx_ids.slice(0, 8).join(", ")}
                    </p>
                  )}
                  <p className="mt-1 text-[11px] italic text-[#767D89]">{ev.limitation}</p>
                  <p className="mono mt-1 text-[10px] text-[#767D89]">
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
            <p className="py-6 text-center text-sm text-[#767D89]">No timeline events found.</p>
          ) : (
            <ol className="space-y-2 border-l-2 border-[#E5E3DE] pl-4 text-xs">
              {timeline.events.map((ev, i) => (
                <li key={`${ev.timestamp}-${i}`} className="relative">
                  <div className="rounded border border-[#E5E3DE] bg-white p-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="mono text-[11px] text-[#767D89]">{ev.timestamp}</span>
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${BADGE_STYLE[ev.evidence_type]}`}
                      >
                        {ev.evidence_type}
                      </span>
                    </div>
                    <p className="mt-1 font-semibold text-[#181A1F]">{ev.title}</p>
                    <p className="text-[#555B66]">{ev.detail}</p>
                    <p className="mono mt-1 text-[10px] text-[#767D89]">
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
