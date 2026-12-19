import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { intelligenceApi } from "../api/intelligenceClient";
import type { IntelligenceOverview } from "../api/intelligenceTypes";
import type { PageId } from "../api/types";
import { ChartFrame } from "../components/ChartFrame";
import { GlossaryTip } from "../components/GlossaryTip";
import { Card, ErrorBanner, LoadingState, NoticeBanner, StatCard } from "../components/intelUi";
import { applyLogDisplay, fmtCompactCount, sanitizeSeries } from "../utils/chartData";
import { fmtInr, fmtInt } from "../utils/format";

export function IntelligenceOverviewPage({
  onNavigate,
}: {
  onNavigate: (page: PageId) => void;
}) {
  const [data, setData] = useState<IntelligenceOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [ptScale, setPtScale] = useState<"linear" | "log">("log");

  useEffect(() => {
    let active = true;
    intelligenceApi
      .overview()
      .then((res) => {
        if (active) setData(res);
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
  }, []);

  if (loading) return <LoadingState label="Loading Phase 5A/5B intelligence overview…" />;
  if (error) return <ErrorBanner message={error} />;
  if (!data) return null;

  const net3 = data.networks_summary.min_shared_cp_3;
  const net2 = data.networks_summary.min_shared_cp_2;

  return (
    <div className="space-y-6">
      {!data.intelligence_ready && (
        <NoticeBanner>
          Some precomputed intelligence Parquet artifacts are unavailable. Displaying available
          metrics only.
        </NoticeBanner>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="Accounts Analysed"
          value={data.accounts_summary ? fmtInt(data.accounts_summary.total_analysed) : "—"}
          sub={
            data.accounts_summary
              ? `${fmtInt(data.accounts_summary.active_accounts)} active · ${fmtInt(
                  data.accounts_summary.zero_tx_accounts,
                )} zero-tx`
              : undefined
          }
        />
        <StatCard
          label="High-Precision Clusters (≥3 CP)"
          value={net3 ? fmtInt(net3.candidate_clusters) : "—"}
          sub={
            net3
              ? `${fmtInt(net3.accounts_in_clusters)} accounts · ${fmtInt(
                  net3.clusters_with_24h_coactivity,
                )} with 24h co-activity`
              : undefined
          }
        />
        <StatCard
          label="High Pass-Through (≥70%)"
          value={
            data.flow_summary
              ? fmtInt(data.flow_summary.accounts_with_high_passthrough_70pct)
              : "—"
          }
          sub={
            data.flow_summary
              ? `Median holding gap: ${data.flow_summary.median_holding_time_min.toFixed(1)} min`
              : undefined
          }
        />
        <StatCard
          label="45k–50k Band Accounts"
          value={
            data.pattern_summary
              ? fmtInt(data.pattern_summary.accounts_with_45k_50k_tx)
              : "—"
          }
          sub={
            data.pattern_summary
              ? `${fmtInt(data.pattern_summary.accounts_with_high_45k_50k_share)} at ≥25% share`
              : undefined
          }
        />
      </div>

      <Card
        title="Intelligence Engine Capabilities"
        subtitle="Five complementary layers explaining what MULEGUARD detects — and each layer's limitations"
      >
        <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-5">
          {[
            ["Behavioural", "Dormancy gaps, monthly bursts, new-account ramp & 45k–50k bands.", "High activity or bands alone can be benign salary/business behaviour."],
            ["Transaction Flow", "1h/24h/168h rolling pass-through proximity & holding-time gaps.", "Single-entry ledger proximity does NOT trace identical funds."],
            ["Peer (LOAO)", "Robust median/MAD z-scores vs similar peers excluding self.", "39,807/40,038 fall back from sparse exact branch_code cohorts."],
            ["Network Discovery", "Sparse shared-CP backbone (≥3 CP), co-activity & Louvain clusters.", "Unsupervised candidates only — never proven criminal rings."],
            ["Evidence v2", "SHA-256 EV_* IDs, 5 provenance tags & grouped occlusion.", "Model outputs are uncalibrated rankings requiring human review."],
          ].map(([name, detects, limit]) => (
            <div key={name} className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3">
              <p className="font-semibold text-[#315EFB]">{name}</p>
              <p className="mt-1 leading-relaxed text-[#2C313A]">{detects}</p>
              <p className="mt-1.5 border-t border-[#E8EBF0] pt-1.5 text-[11px] text-[#8792A2]">
                Limit: {limit}
              </p>
            </div>
          ))}
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <ChartFrame
          title="Pass-Through Ratio Distribution (Active Accounts)"
          subtitle="Share of incoming funds followed by outgoing transfers within 24h (proximity only)"
          height={256}
          scaleMode={ptScale}
          onScaleChange={setPtScale}
          isEmpty={data.pass_through_histogram.length === 0}
          emptyText="No flow histogram available."
          footer={
            <span>
              Pass-through ratio definition <GlossaryTip id="pass-through" /> ·{" "}
              {ptScale === "log" ? "Log₁₀(count + 1) scale reveals high-ratio tail." : "Linear scale."}
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={applyLogDisplay(
                sanitizeSeries(data.pass_through_histogram, ["count"]),
                "count",
                ptScale === "log",
              )}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#697386" }} />
              <YAxis
                tick={{ fontSize: 11, fill: "#697386" }}
                tickFormatter={(v: number) =>
                  ptScale === "log" ? `10^${v.toFixed(1)}` : fmtCompactCount(v)
                }
              />
              <Tooltip
                formatter={(_v: number, _n: string, props: { payload?: { _raw?: number } }) => [
                  fmtInt(props?.payload?._raw ?? 0),
                  "Active Accounts",
                ]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Bar dataKey="_plot" fill="#315EFB" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>

        <ChartFrame
          title="LOAO Branch Peer Deviation (distinct_cp_branch_z)"
          subtitle="Exact leave-one-account-out robust MAD z-score (training-only baseline)"
          height={256}
          isEmpty={data.peer_anomaly_histogram.length === 0}
          emptyText="No peer histogram available."
          footer={
            <span>
              LOAO methodology <GlossaryTip id="loao" /> · Higher positive values = more distinct
              counterparties than peers.
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sanitizeSeries(data.peer_anomaly_histogram, ["count"])}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#697386" }} />
              <YAxis tick={{ fontSize: 11, fill: "#697386" }} tickFormatter={fmtCompactCount} />
              <Tooltip
                formatter={(v: number) => [fmtInt(v), "Accounts"]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Bar dataKey="count" fill="#5A78F0" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Transaction Flow Summary" subtitle="Reversals excluded from gross totals">
          {data.flow_summary ? (
            <dl className="space-y-2 text-sm">
              <div className="flex justify-between">
                <dt className="text-[#697386]">Gross Inflow</dt>
                <dd className="mono font-medium">{fmtInr(data.flow_summary.total_gross_inflow_inr)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#697386]">Gross Outflow</dt>
                <dd className="mono font-medium">{fmtInr(data.flow_summary.total_gross_outflow_inr)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#697386]">Reversal Entries</dt>
                <dd className="mono font-medium">{fmtInt(data.flow_summary.total_reversal_rows)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#697386]">1h Pass-Through Accts</dt>
                <dd className="mono font-medium">
                  {fmtInt(data.flow_summary.accounts_with_1h_passthrough)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#697386]">p90 Pass-Through Ratio</dt>
                <dd className="mono font-medium">
                  {data.flow_summary.p90_pass_through_ratio_active.toFixed(4)}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-sm text-[#8792A2]">Unavailable.</p>
          )}
        </Card>

        <Card title="Candidate Network Tiers" subtitle="Unsupervised shared-counterparty structure">
          <div className="space-y-3 text-sm">
            {net3 && (
              <div className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3">
                <p className="font-semibold text-[#171923]">min_shared_cp ≥ 3 (High-Precision)</p>
                <p className="mt-1 text-xs text-[#697386]">
                  {fmtInt(net3.candidate_clusters)} clusters · max priority{" "}
                  <span className="mono">{net3.max_priority_score.toFixed(3)}</span> ·{" "}
                  {fmtInt(net3.high_priority_ge_0_35)} ≥ 0.35
                </p>
              </div>
            )}
            {net2 && (
              <div className="rounded border border-[#E8EBF0] bg-white p-3">
                <p className="font-medium text-[#171923]">min_shared_cp ≥ 2 (Exploratory)</p>
                <p className="mt-1 text-xs text-[#697386]">
                  {fmtInt(net2.candidate_clusters)} clusters · noisier tier (permutation p = 0.972
                  in train eval)
                </p>
              </div>
            )}
            <div className="flex gap-2 pt-1">
              <button
                type="button"
                onClick={() => onNavigate("coordinated-networks")}
                className="rounded border border-[#315EFB] bg-[#EEF2FF] px-3 py-1.5 text-xs font-medium text-[#315EFB] hover:bg-[#E0E7FF]"
              >
                Open Coordinated Networks
              </button>
              <button
                type="button"
                onClick={() => onNavigate("flow-evidence")}
                className="rounded border border-[#E8EBF0] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB]"
              >
                Flow & Evidence Lab
              </button>
            </div>
          </div>
        </Card>

        <Card title="Active Run & Freshness" subtitle="Source provenance and validation checks">
          <dl className="space-y-2 text-xs">
            <div className="flex justify-between">
              <dt className="text-[#697386]">Active Model</dt>
              <dd className="mono font-medium">{data.active_run?.model_id ?? "None"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#697386]">Score Label</dt>
              <dd className="font-medium text-[#B45309]">UNCALIBRATED</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#697386]">cv_oof / frozen</dt>
              <dd className="mono">
                {data.active_run
                  ? `${fmtInt(data.active_run.train_oof_count)} / ${fmtInt(
                      data.active_run.test_scored_count,
                    )}`
                  : "—"}
              </dd>
            </div>
            {data.validation_freshness && (
              <>
                <div className="flex justify-between">
                  <dt className="text-[#697386]">Cutoff Causality Check</dt>
                  <dd className="font-medium text-[#0D7A5F]">
                    {data.validation_freshness.cutoff_causality_ok ? "Passed" : "Check"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#697386]">Evidence IDs Reproducible</dt>
                  <dd className="font-medium text-[#0D7A5F]">
                    {data.validation_freshness.evidence_reproducible ? "Passed" : "Check"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#697386]">≥3 CP Perm p-value</dt>
                  <dd className="mono">
                    {data.validation_freshness.min3_perm_p_value ?? "—"} (ARI{" "}
                    {data.validation_freshness.min3_louvain_ari ?? "—"})
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#697386]">Validation Peak RSS</dt>
                  <dd className="mono">{data.validation_freshness.peak_rss_mb ?? "—"} MB</dd>
                </div>
              </>
            )}
          </dl>
        </Card>
      </div>

      <Card title="Analytical Transparency & Limitations">
        <ul className="list-disc space-y-1 pl-5 text-xs leading-relaxed text-[#697386]">
          {data.limitations.map((lim) => (
            <li key={lim}>{lim}</li>
          ))}
        </ul>
      </Card>
    </div>
  );
}
