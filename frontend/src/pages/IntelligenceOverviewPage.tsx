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
import { Card, ErrorBanner, LoadingState, NoticeBanner, StatCard } from "../components/intelUi";
import { fmtInr, fmtInt } from "../utils/format";

export function IntelligenceOverviewPage({
  onNavigate,
}: {
  onNavigate: (page: PageId) => void;
}) {
  const [data, setData] = useState<IntelligenceOverview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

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

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Pass-Through Ratio Distribution (Active Accounts)"
          subtitle="24h strictly-prior-credit proximity ratio — NOT direct fund tracing"
        >
          {data.pass_through_histogram.length === 0 ? (
            <p className="py-8 text-center text-sm text-[#767D89]">No flow histogram available.</p>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.pass_through_histogram}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E3DE" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#555B66" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#555B66" }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#1D4E89" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card
          title="LOAO Branch Peer Deviation (distinct_cp_branch_z)"
          subtitle="Exact leave-one-account-out robust MAD z-score (training-only baseline)"
        >
          {data.peer_anomaly_histogram.length === 0 ? (
            <p className="py-8 text-center text-sm text-[#767D89]">No peer histogram available.</p>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.peer_anomaly_histogram}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E3DE" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#555B66" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#555B66" }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#4B6B94" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Transaction Flow Summary" subtitle="Reversals excluded from gross totals">
          {data.flow_summary ? (
            <dl className="space-y-2 text-sm">
              <div className="flex justify-between">
                <dt className="text-[#555B66]">Gross Inflow</dt>
                <dd className="mono font-medium">{fmtInr(data.flow_summary.total_gross_inflow_inr)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#555B66]">Gross Outflow</dt>
                <dd className="mono font-medium">{fmtInr(data.flow_summary.total_gross_outflow_inr)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#555B66]">Reversal Entries</dt>
                <dd className="mono font-medium">{fmtInt(data.flow_summary.total_reversal_rows)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#555B66]">1h Pass-Through Accts</dt>
                <dd className="mono font-medium">
                  {fmtInt(data.flow_summary.accounts_with_1h_passthrough)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#555B66]">p90 Pass-Through Ratio</dt>
                <dd className="mono font-medium">
                  {data.flow_summary.p90_pass_through_ratio_active.toFixed(4)}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-sm text-[#767D89]">Unavailable.</p>
          )}
        </Card>

        <Card title="Candidate Network Tiers" subtitle="Unsupervised shared-counterparty structure">
          <div className="space-y-3 text-sm">
            {net3 && (
              <div className="rounded border border-[#E5E3DE] bg-[#F7F6F3] p-3">
                <p className="font-semibold text-[#181A1F]">min_shared_cp ≥ 3 (High-Precision)</p>
                <p className="mt-1 text-xs text-[#555B66]">
                  {fmtInt(net3.candidate_clusters)} clusters · max priority{" "}
                  <span className="mono">{net3.max_priority_score.toFixed(3)}</span> ·{" "}
                  {fmtInt(net3.high_priority_ge_0_35)} ≥ 0.35
                </p>
              </div>
            )}
            {net2 && (
              <div className="rounded border border-[#E5E3DE] bg-white p-3">
                <p className="font-medium text-[#181A1F]">min_shared_cp ≥ 2 (Exploratory)</p>
                <p className="mt-1 text-xs text-[#555B66]">
                  {fmtInt(net2.candidate_clusters)} clusters · noisier tier (permutation p = 0.972
                  in train eval)
                </p>
              </div>
            )}
            <div className="flex gap-2 pt-1">
              <button
                type="button"
                onClick={() => onNavigate("coordinated-networks")}
                className="rounded border border-[#1D4E89] bg-[#EEF3F9] px-3 py-1.5 text-xs font-medium text-[#1D4E89] hover:bg-[#DCE7F4]"
              >
                Open Coordinated Networks
              </button>
              <button
                type="button"
                onClick={() => onNavigate("flow-evidence")}
                className="rounded border border-[#E5E3DE] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
              >
                Flow & Evidence Lab
              </button>
            </div>
          </div>
        </Card>

        <Card title="Active Run & Freshness" subtitle="Source provenance and validation checks">
          <dl className="space-y-2 text-xs">
            <div className="flex justify-between">
              <dt className="text-[#555B66]">Active Model</dt>
              <dd className="mono font-medium">{data.active_run?.model_id ?? "None"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#555B66]">Score Label</dt>
              <dd className="font-medium text-[#92400E]">UNCALIBRATED</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#555B66]">cv_oof / frozen</dt>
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
                  <dt className="text-[#555B66]">Cutoff Causality Check</dt>
                  <dd className="font-medium text-[#166534]">
                    {data.validation_freshness.cutoff_causality_ok ? "Passed" : "Check"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#555B66]">Evidence IDs Reproducible</dt>
                  <dd className="font-medium text-[#166534]">
                    {data.validation_freshness.evidence_reproducible ? "Passed" : "Check"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#555B66]">≥3 CP Perm p-value</dt>
                  <dd className="mono">
                    {data.validation_freshness.min3_perm_p_value ?? "—"} (ARI{" "}
                    {data.validation_freshness.min3_louvain_ari ?? "—"})
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#555B66]">Validation Peak RSS</dt>
                  <dd className="mono">{data.validation_freshness.peak_rss_mb ?? "—"} MB</dd>
                </div>
              </>
            )}
          </dl>
        </Card>
      </div>

      <Card title="Analytical Transparency & Limitations">
        <ul className="list-disc space-y-1 pl-5 text-xs leading-relaxed text-[#555B66]">
          {data.limitations.map((lim) => (
            <li key={lim}>{lim}</li>
          ))}
        </ul>
      </Card>
    </div>
  );
}
