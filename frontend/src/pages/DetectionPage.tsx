import { useCallback, useEffect, useState } from "react";
import { Play, RefreshCw } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { ModelSummary, RunRecord } from "../api/types";
import { BenchmarksComparisonPanel } from "../components/BenchmarksComparisonPanel";
import { EvaluationCurvesPanel } from "../components/EvaluationCurvesPanel";
import { Card, EmptyState, ErrorBlock, LoadingBlock, SourceBadge } from "../components/ui";
import { fmtDate, fmtInt } from "../utils/format";

export function DetectionPage({
  onRunCompleted,
}: {
  onRunCompleted?: (modelId: string) => void;
}) {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [mRes, rRes] = await Promise.all([api.models(), api.runs()]);
      setModels(mRes.models);
      setRuns(rRes.runs);
      setSelectedModel((prev) => {
        if (prev) return prev;
        const def = mRes.models.find((m) => m.is_default) ?? mRes.models[0];
        return def?.model_id ?? "";
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load detection centre.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const activeRun = runs.find((r) => r.status === "queued" || r.status === "running");

  // Poll while a run is queued or running.
  useEffect(() => {
    if (!activeRun) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await api.runDetail(activeRun.run_id);
        setRuns((prev) => prev.map((r) => (r.run_id === updated.run_id ? updated : r)));
        if (updated.status === "completed") {
          setNotice(`Run ${updated.run_id} completed (${fmtInt(updated.total_accounts)} accounts).`);
          onRunCompleted?.(updated.model_id);
        } else if (updated.status === "failed") {
          setError(updated.error_message ?? `Run ${updated.run_id} failed.`);
        }
      } catch {
        // Retry on next poll tick
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeRun, onRunCompleted]);

  const handleStartRun = async () => {
    if (!selectedModel || activeRun) return;
    setStarting(true);
    setError(null);
    setNotice(null);
    try {
      const created = await api.startRun(selectedModel);
      setRuns((prev) => [created, ...prev.filter((r) => r.run_id !== created.run_id)]);
      if (created.status === "completed") {
        setNotice(`Run ${created.run_id} completed (${fmtInt(created.total_accounts)} accounts).`);
        onRunCompleted?.(created.model_id);
      } else {
        setNotice(`Inference run ${created.run_id} started.`);
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setError("Another detection run is already in progress. Wait for completion before starting a new run.");
      } else {
        setError(err instanceof Error ? err.message : "Failed to start detection run.");
      }
    } finally {
      setStarting(false);
    }
  };

  if (loading) return <LoadingBlock label="Loading registered models and runs…" />;

  return (
    <div className="space-y-6">
      {error && <ErrorBlock message={error} onRetry={loadAll} />}
      {notice && (
        <div className="rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-4 py-2.5 text-xs font-medium text-[#0D7A5F]">
          {notice}
        </div>
      )}

      {/* Launch Panel */}
      <Card className="p-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="flex-1 space-y-1.5">
            <h2 className="text-sm font-semibold text-[#171923]">
              Start Inference-Only Detection Run
            </h2>
            <p className="text-xs text-[#697386]">
              Loads a frozen offline baseline artifact. Training accounts receive strictly{" "}
              <span className="mono font-medium">cv_oof</span> scores; unlabelled test accounts
              receive <span className="mono font-medium">frozen_baseline_v1</span> scores.
              Dashboard runs never retrain models.
            </p>
            <div className="pt-2">
              <label htmlFor="model-select" className="block text-[11px] font-medium uppercase tracking-wide text-[#697386]">
                Approved Model
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={Boolean(activeRun) || starting}
                className="mt-1 w-full max-w-md rounded-md border border-[#D5DBE4] bg-white px-3 py-2 text-sm text-[#171923] focus:border-[#315EFB] focus:outline-none"
              >
                {models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.display_name} ({m.model_id}){m.is_default ? " — Default" : ""}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadAll}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#D5DBE4] bg-white px-3 py-2 text-xs font-medium text-[#697386] hover:bg-[#F8F9FB]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
            <button
              type="button"
              onClick={handleStartRun}
              disabled={!selectedModel || Boolean(activeRun) || starting}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#315EFB] px-4 py-2 text-xs font-medium text-white hover:bg-[#2448D8] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {activeRun ? "Run in Progress…" : starting ? "Starting…" : "Start Detection Run"}
            </button>
          </div>
        </div>

        {activeRun && (
          <div className="mt-4 rounded border border-[#C7D2FE] bg-[#EEF2FF] p-3">
            <div className="flex items-center justify-between text-xs text-[#315EFB]">
              <span className="mono font-medium">
                {activeRun.run_id} · {activeRun.status.toUpperCase()}
              </span>
              <span className="mono">{activeRun.progress_pct}%</span>
            </div>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white">
              <div
                className="h-full bg-[#315EFB] transition-all"
                style={{ width: `${activeRun.progress_pct}%` }}
              />
            </div>
          </div>
        )}
      </Card>

      {/* Registered Models */}
      <Card className="overflow-hidden">
        <div className="border-b border-[#E8EBF0] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[#171923]">Registered Baseline Models</h2>
          <p className="text-xs text-[#8792A2]">
            CV metrics below evaluate cohort ranking quality only — never individual account scores.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#E8EBF0] bg-[#F8F9FB] text-[11px] uppercase tracking-wide text-[#697386]">
              <tr>
                <th className="px-4 py-2.5">Model ID</th>
                <th className="px-4 py-2.5">Version</th>
                <th className="px-4 py-2.5">Features</th>
                <th className="px-4 py-2.5">CV ROC-AUC</th>
                <th className="px-4 py-2.5">CV PR-AUC</th>
                <th className="px-4 py-2.5">Calibration</th>
                <th className="px-4 py-2.5">Artifact</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E8EBF0]">
              {models.map((m) => (
                <tr key={m.model_id} className="hover:bg-[#F8F9FB]">
                  <td className="px-4 py-3">
                    <p className="mono font-medium text-[#171923]">{m.model_id}</p>
                    <p className="text-[11px] text-[#8792A2]">{m.display_name}</p>
                  </td>
                  <td className="mono px-4 py-3 text-[#697386]">v{m.model_version}</td>
                  <td className="px-4 py-3 text-[#697386]">
                    <span className="mono">{m.n_total_features}</span> ({m.feature_version})
                  </td>
                  <td className="mono px-4 py-3 text-[#171923]">
                    {m.cv_roc_auc_mean !== null
                      ? `${m.cv_roc_auc_mean.toFixed(4)} ± ${(m.cv_roc_auc_std ?? 0).toFixed(4)}`
                      : "—"}
                  </td>
                  <td className="mono px-4 py-3 text-[#171923]">
                    {m.cv_pr_auc_mean !== null
                      ? `${m.cv_pr_auc_mean.toFixed(4)} ± ${(m.cv_pr_auc_std ?? 0).toFixed(4)}`
                      : "—"}
                  </td>
                  <td className="px-4 py-3">
                    <span className="rounded border border-[#FDE68A] bg-[#FFFBEB] px-1.5 py-0.5 text-[10px] font-medium uppercase text-[#B45309]">
                      {m.calibration_status}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <span className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-medium text-[#0D7A5F]">
                      {m.artifact_present ? "Ready" : "Missing"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Run History */}
      <Card className="overflow-hidden">
        <div className="border-b border-[#E8EBF0] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[#171923]">Detection Run History</h2>
        </div>
        {runs.length === 0 ? (
          <div className="p-6">
            <EmptyState
              title="No detection runs yet"
              description="Select an approved model above and click Start Detection Run to generate immutable prediction snapshots."
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E8EBF0] bg-[#F8F9FB] text-[11px] uppercase tracking-wide text-[#697386]">
                <tr>
                  <th className="px-4 py-2.5">Run ID</th>
                  <th className="px-4 py-2.5">Model / Version</th>
                  <th className="px-4 py-2.5">Dataset SHA-256</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Prediction Sources</th>
                  <th className="px-4 py-2.5 text-right">Total Accounts</th>
                  <th className="px-4 py-2.5">Completed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8EBF0]">
                {runs.map((r) => (
                  <tr key={r.run_id} className="hover:bg-[#F8F9FB]">
                    <td className="mono px-4 py-3 font-medium text-[#171923]">{r.run_id}</td>
                    <td className="px-4 py-3">
                      <p className="mono text-[#171923]">{r.model_id}</p>
                      <p className="text-[11px] text-[#8792A2]">
                        v{r.model_version} · {r.feature_version}
                      </p>
                    </td>
                    <td className="mono px-4 py-3 text-[#697386]">{r.dataset_sha256 || "—"}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                          r.status === "completed"
                            ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#0D7A5F]"
                            : r.status === "failed"
                              ? "border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]"
                              : "border-[#C7D2FE] bg-[#EEF2FF] text-[#315EFB]"
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <SourceBadge source="cv_oof" />
                        <span className="mono text-[11px] text-[#697386]">
                          {fmtInt(r.train_oof_count)}
                        </span>
                        <SourceBadge source="frozen_baseline_v1" />
                        <span className="mono text-[11px] text-[#697386]">
                          {fmtInt(r.test_scored_count)}
                        </span>
                      </div>
                    </td>
                    <td className="mono px-4 py-3 text-right text-[#171923]">
                      {fmtInt(r.total_accounts)}
                    </td>
                    <td className="mono px-4 py-3 text-[#697386]">{fmtDate(r.completed_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <div className="space-y-2.5">
        <div>
          <h2 className="text-sm font-semibold tracking-[-0.015em] text-[#171923]">
            Model Evaluation Curves (Exact cv_oof Training Reference)
          </h2>
          <p className="text-xs text-[#697386]">
            True ROC & Precision-Recall curves computed directly from out-of-fold validation
            predictions — never reconstructed from aggregate metrics.
          </p>
        </div>
        <EvaluationCurvesPanel />
      </div>

      <BenchmarksComparisonPanel />
    </div>
  );
}
