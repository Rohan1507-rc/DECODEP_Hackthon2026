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
import { api } from "../api/client";
import type { OverviewResponse, PageId } from "../api/types";
import { Card, ErrorBlock, LoadingBlock, MetricCard, SourceBadge } from "../components/ui";
import { fmtDate, fmtInt } from "../utils/format";

export function OverviewPage({
  onNavigate,
}: {
  onNavigate: (page: PageId) => void;
}) {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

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
      <div className="rounded-md border border-[#C9D9EC] bg-[#EEF3F9] px-4 py-2.5 text-xs text-[#1D4E89]">
        <span className="font-semibold">Data vs Model Separation:</span>{" "}
        {data.disclaimer}
      </div>

      {/* Observed Dataset KPIs */}
      <div>
        <div className="mb-2.5 flex items-baseline justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#555B66]">
            Observed Dataset Records
          </h2>
          <span className="mono text-[11px] text-[#767D89]">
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
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#555B66]">
            Latest Detection Run
          </h2>
          <button
            type="button"
            onClick={() => onNavigate("detection")}
            className="text-xs font-medium text-[#1D4E89] hover:underline"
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
        <Card className="p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#181A1F]">
                Model Score Distribution — Test Accounts
              </h3>
              <p className="text-xs text-[#767D89]">
                Unlabelled test accounts scored by frozen model (log-scale count or raw bins)
              </p>
            </div>
            <SourceBadge source="frozen_baseline_v1" />
          </div>
          {data.score_histogram_frozen.length > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.score_histogram_frozen}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE4" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#555B66" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#555B66" }} />
                  <Tooltip
                    formatter={(v: number) => [fmtInt(v), "Accounts"]}
                    contentStyle={{
                      borderColor: "#E5E3DE",
                      fontSize: 12,
                      borderRadius: 6,
                    }}
                  />
                  <Bar dataKey="count" fill="#1D4E89" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-16 text-center text-xs text-[#767D89]">
              No completed run available yet.
            </p>
          )}
        </Card>

        <Card className="p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#181A1F]">
                Model Score Distribution — Training OOF
              </h3>
              <p className="text-xs text-[#767D89]">
                Strictly out-of-fold validation scores for training reference accounts
              </p>
            </div>
            <SourceBadge source="cv_oof" />
          </div>
          {data.score_histogram_oof.length > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.score_histogram_oof}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE4" />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#555B66" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#555B66" }} />
                  <Tooltip
                    formatter={(v: number) => [fmtInt(v), "Accounts"]}
                    contentStyle={{
                      borderColor: "#E5E3DE",
                      fontSize: 12,
                      borderRadius: 6,
                    }}
                  />
                  <Bar dataKey="count" fill="#4A5A9E" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-16 text-center text-xs text-[#767D89]">
              No completed run available yet.
            </p>
          )}
        </Card>
      </div>

      {/* Dataset Activity & Run History */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#181A1F]">
            Transactions by Year (Observed)
          </h3>
          <p className="mb-3 text-xs text-[#767D89]">Actual NFPC transaction volume per year</p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.yearly_tx_volume}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE4" />
                <XAxis dataKey="year" tick={{ fontSize: 11, fill: "#555B66" }} />
                <YAxis
                  tick={{ fontSize: 11, fill: "#555B66" }}
                  tickFormatter={(v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : `${Math.round(v / 1e3)}k`)}
                />
                <Tooltip
                  formatter={(v: number) => [fmtInt(v), "Transactions"]}
                  contentStyle={{ borderColor: "#E5E3DE", fontSize: 12, borderRadius: 6 }}
                />
                <Bar dataKey="tx_count" fill="#52606D" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#181A1F]">
            Account Activity Distribution
          </h3>
          <p className="mb-3 text-xs text-[#767D89]">All accounts grouped by transaction count</p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.activity_buckets}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ECEAE4" />
                <XAxis dataKey="tier" tick={{ fontSize: 10, fill: "#555B66" }} />
                <YAxis tick={{ fontSize: 11, fill: "#555B66" }} />
                <Tooltip
                  formatter={(v: number) => [fmtInt(v), "Accounts"]}
                  contentStyle={{ borderColor: "#E5E3DE", fontSize: 12, borderRadius: 6 }}
                />
                <Bar dataKey="accounts" fill="#7B8794" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#181A1F]">Recent Detection Runs</h3>
          <p className="mb-3 text-xs text-[#767D89]">Inference-only runs persisted in SQLite</p>
          {runChartData.length > 0 ? (
            <div className="space-y-2">
              {data.recent_runs.slice(0, 5).map((r) => (
                <div
                  key={r.run_id}
                  className="flex items-center justify-between rounded border border-[#ECEAE4] bg-[#FAF9F7] px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <p className="mono truncate font-medium text-[#181A1F]">{r.run_id}</p>
                    <p className="truncate text-[11px] text-[#767D89]">{r.model_id}</p>
                  </div>
                  <div className="shrink-0 text-right">
                    <span className="rounded border border-[#C6E6D0] bg-[#F0FDF4] px-1.5 py-0.5 text-[10px] font-medium uppercase text-[#166534]">
                      {r.status}
                    </span>
                    <p className="mono mt-0.5 text-[10px] text-[#767D89]">
                      {fmtInt(r.total_accounts)} accts
                    </p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-12 text-center text-xs text-[#767D89]">No detection runs recorded.</p>
          )}
        </Card>
      </div>
    </div>
  );
}
