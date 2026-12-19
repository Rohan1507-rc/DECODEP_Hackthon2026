import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import type { OverviewResponse, PageId } from "../api/types";
import { ChartFrame } from "../components/ChartFrame";
import { GlossaryTip } from "../components/GlossaryTip";
import { Card, ErrorBlock, LoadingBlock, MetricCard, SourceBadge } from "../components/ui";
import { applyLogDisplay, fmtCompactCount, sanitizeSeries } from "../utils/chartData";
import { fmtDate, fmtInt } from "../utils/format";

export function OverviewPage({
  onNavigate,
}: {
  onNavigate: (page: PageId) => void;
}) {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [histScale, setHistScale] = useState<"linear" | "log">("log");

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.overview());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch overview.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  if (loading) return <LoadingBlock label="Loading overview metrics…" />;
  if (error || !data) return <ErrorBlock message={error ?? "No overview data"} onRetry={load} />;

  const { dataset, latest_run } = data;
  const runChartData = [...data.recent_runs].reverse().map((r) => ({
    run: r.run_id.slice(4, 10),
    train_oof: r.train_oof_count,
    test_scored: r.test_scored_count,
    status: r.status,
  }));

  return (
    <div className="space-y-6">
      <div className="rounded-md border border-[#C7D2FE] bg-[#EEF2FF] px-4 py-2.5 text-xs text-[#315EFB]">
        <span className="font-semibold">Data vs Model Separation:</span>{" "}
        {data.disclaimer}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-[12px] border border-[#23273A] bg-[#171923] px-5 py-4 text-xs text-white shadow-sm">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[10.5px] font-semibold uppercase tracking-[0.08em] text-[#93B0FF]">
              MULEGUARD AI · Intelligent Financial Crime Detection & Investigation
            </span>
            <span className="rounded-full border border-[#315EFB]/50 bg-[#315EFB]/20 px-2 py-0.5 text-[10px] font-semibold text-[#C7D2FE]">
              NFPC RESEARCH
            </span>
          </div>
          <p className="mt-1.5 text-[14px] font-semibold tracking-[-0.015em] text-white">
            Detect suspicious accounts. Understand risk evidence. Explore connected counterparties. Investigate and document cases.
          </p>
          <p className="mt-1 text-[12px] text-[#A0AEC0]">
            Workflow: <span className="font-medium text-white">Detect → Analyze → Connect → Investigate → Report</span> · Demo account{" "}
            <span className="mono text-white">ACCT_044172</span> · Cluster <span className="mono text-white">COMP_00001</span>
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2">
          <button
            type="button"
            onClick={() => onNavigate("walkthrough")}
            className="rounded-lg bg-[#315EFB] px-3.5 py-2 font-semibold text-white transition-colors hover:bg-[#2448D8]"
          >
            Start Here (Tour) →
          </button>
          <button
            type="button"
            onClick={() => onNavigate("coordinated-networks")}
            className="rounded-lg border border-white/15 bg-white/5 px-3.5 py-2 font-medium text-white transition-colors hover:bg-white/10"
          >
            Coordinated Networks
          </button>
        </div>
      </div>

      {/* Observed Dataset KPIs */}
      <div>
        <div className="mb-2.5 flex items-baseline justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#697386]">
            Observed Dataset Records
          </h2>
          <span className="mono text-[11px] text-[#8792A2]">
            {dataset.min_timestamp?.slice(0, 10) ?? "—"} to{" "}
            {dataset.max_timestamp?.slice(0, 10) ?? "—"}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <MetricCard
            label="Total Transactions"
            value={fmtInt(dataset.transaction_count)}
            sublabel="Single currency (INR), reversals preserved"
            badge="Observed"
          />
          <MetricCard
            label="Total Accounts"
            value={fmtInt(dataset.account_count)}
            sublabel={`${fmtInt(dataset.zero_tx_account_count)} zero-transaction accounts`}
            badge="Observed"
          />
          <MetricCard
            label="Counterparties (CP_*)"
            value={fmtInt(dataset.counterparty_count)}
            sublabel="Distinct external/pseudo nodes (bipartite)"
            badge="Observed"
          />
          <MetricCard
            label="Train / Test Split"
            value={`${fmtInt(dataset.train_account_count)} / ${fmtInt(dataset.test_account_count)}`}
            sublabel="Labelled ref. vs unlabelled test accounts"
            badge="Split"
          />
        </div>
      </div>

      {/* Model Inference Run KPIs */}
      <div>
        <div className="mb-2.5 flex items-baseline justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#697386]">
            Latest Detection Run
          </h2>
          <button
            type="button"
            onClick={() => onNavigate("detection")}
            className="text-xs font-medium text-[#315EFB] hover:underline"
          >
            Open Detection Centre →
          </button>
        </div>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <MetricCard
            label="Accounts Processed"
            value={latest_run ? fmtInt(latest_run.total_accounts) : "0"}
            sublabel={
              latest_run
                ? `${fmtInt(latest_run.train_oof_count)} cv_oof · ${fmtInt(latest_run.test_scored_count)} frozen`
                : "No completed run yet"
            }
            badge="Inference"
          />
          <MetricCard
            label="Run Status"
            value={latest_run ? latest_run.status.toUpperCase() : "NONE"}
            sublabel={latest_run ? fmtDate(latest_run.completed_at) : "Start a run in Detection Centre"}
            badge={latest_run?.model_id ?? "—"}
          />
          <MetricCard
            label="Available Models"
            value={fmtInt(data.models_available)}
            sublabel="Frozen offline baseline artifacts"
            badge="Registry"
          />
          <MetricCard
            label="Score Basis"
            value="Uncalibrated"
            sublabel={data.score_display_label}
            badge="Triage"
          />
        </div>
      </div>

      {/* Separate Score Distributions (Never mixed!) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ChartFrame
          title="Model Score Distribution — Test Accounts"
          subtitle="Unlabelled test accounts scored by frozen model (exact count shown in tooltip)"
          badge={<SourceBadge source="frozen_baseline_v1" />}
          scaleMode={histScale}
          onScaleChange={setHistScale}
          isEmpty={data.score_histogram_frozen.length === 0}
          emptyText="No completed run available yet."
          footer={
            <span>
              {histScale === "log"
                ? "Log₁₀(count + 1) scale reveals the high-score tail."
                : "Linear scale shows dominant 0.0–0.1 bin."}{" "}
              <GlossaryTip id="uncalibrated" />
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={applyLogDisplay(
                sanitizeSeries(data.score_histogram_frozen, ["count"]),
                "count",
                histScale === "log",
              )}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#697386" }} />
              <YAxis
                tick={{ fontSize: 11, fill: "#697386" }}
                tickFormatter={(v: number) =>
                  histScale === "log" ? `10^${v.toFixed(1)}` : fmtCompactCount(v)
                }
              />
              <Tooltip
                formatter={(_v: number, _n: string, props: { payload?: { _raw?: number } }) => [
                  fmtInt(props?.payload?._raw ?? 0),
                  "Test Accounts",
                ]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Legend formatter={() => "Test accounts (frozen_baseline_v1)"} />
              <Bar dataKey="_plot" name="frozen_baseline_v1" fill="#315EFB" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>

        <ChartFrame
          title="Model Score Distribution — Training OOF"
          subtitle="Strictly out-of-fold validation scores for training reference accounts"
          badge={<SourceBadge source="cv_oof" />}
          scaleMode={histScale}
          onScaleChange={setHistScale}
          isEmpty={data.score_histogram_oof.length === 0}
          emptyText="No completed run available yet."
          footer={
            <span>
              Separate population from test accounts. <GlossaryTip id="cv-oof" />
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={applyLogDisplay(
                sanitizeSeries(data.score_histogram_oof, ["count"]),
                "count",
                histScale === "log",
              )}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#697386" }} />
              <YAxis
                tick={{ fontSize: 11, fill: "#697386" }}
                tickFormatter={(v: number) =>
                  histScale === "log" ? `10^${v.toFixed(1)}` : fmtCompactCount(v)
                }
              />
              <Tooltip
                formatter={(_v: number, _n: string, props: { payload?: { _raw?: number } }) => [
                  fmtInt(props?.payload?._raw ?? 0),
                  "Training Accounts",
                ]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Legend formatter={() => "Training OOF accounts (cv_oof)"} />
              <Bar dataKey="_plot" name="cv_oof" fill="#4338CA" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>

      {/* Dataset Activity & Run History */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <ChartFrame
          title="Transactions by Year (Observed)"
          subtitle="Actual NFPC transaction volume per year"
          height={208}
          isEmpty={data.yearly_tx_volume.length === 0}
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sanitizeSeries(data.yearly_tx_volume, ["tx_count"])}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="year" tick={{ fontSize: 11, fill: "#697386" }} />
              <YAxis tick={{ fontSize: 11, fill: "#697386" }} tickFormatter={fmtCompactCount} />
              <Tooltip
                formatter={(v: number) => [fmtInt(v), "Transactions"]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Bar dataKey="tx_count" fill="#334155" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>

        <ChartFrame
          title="Account Activity Distribution"
          subtitle="All accounts grouped by transaction count"
          height={208}
          isEmpty={data.activity_buckets.length === 0}
        >
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sanitizeSeries(data.activity_buckets, ["accounts"])}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis dataKey="tier" tick={{ fontSize: 10, fill: "#697386" }} />
              <YAxis tick={{ fontSize: 11, fill: "#697386" }} tickFormatter={fmtCompactCount} />
              <Tooltip
                formatter={(v: number) => [fmtInt(v), "Accounts"]}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 12, borderRadius: 6 }}
              />
              <Bar dataKey="accounts" fill="#64748B" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartFrame>

        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#171923]">Recent Detection Runs</h3>
          <p className="mb-3 text-xs text-[#8792A2]">Inference-only runs persisted in SQLite</p>
          {runChartData.length > 0 ? (
            <div className="space-y-2">
              {data.recent_runs.slice(0, 5).map((r) => (
                <div
                  key={r.run_id}
                  className="flex items-center justify-between rounded border border-[#E8EBF0] bg-[#F8F9FB] px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <p className="mono truncate font-medium text-[#171923]">{r.run_id}</p>
                    <p className="truncate text-[11px] text-[#8792A2]">{r.model_id}</p>
                  </div>
                  <div className="shrink-0 text-right">
                    <span className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-medium uppercase text-[#0D7A5F]">
                      {r.status}
                    </span>
                    <p className="mono mt-0.5 text-[10px] text-[#8792A2]">
                      {fmtInt(r.total_accounts)} accts
                    </p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-12 text-center text-xs text-[#8792A2]">No detection runs recorded.</p>
          )}
        </Card>
      </div>
    </div>
  );
}
