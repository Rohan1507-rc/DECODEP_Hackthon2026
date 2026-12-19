import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import type { DatasetMetadata, DatasetValidationResponse } from "../api/types";
import { Card, ErrorBlock, LoadingBlock, MetricCard } from "../components/ui";
import { fmtDate, fmtInt } from "../utils/format";

export function DatasetsPage() {
  const [meta, setMeta] = useState<DatasetMetadata | null>(null);
  const [validation, setValidation] = useState<DatasetValidationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [validating, setValidating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setMeta(await api.datasetMetadata());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dataset metadata.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const handleRevalidate = async () => {
    setValidating(true);
    setError(null);
    try {
      const res = await api.validateDataset();
      setValidation(res);
      setMeta(await api.datasetMetadata());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Validation failed.");
    } finally {
      setValidating(false);
    }
  };

  if (loading) return <LoadingBlock label="Loading dataset metadata…" />;
  if (error || !meta) return <ErrorBlock message={error ?? "Dataset unavailable"} onRetry={load} />;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard label="Transactions" value={fmtInt(meta.transaction_count)} sublabel="Currency: INR" badge="Observed" />
        <MetricCard label="Accounts" value={fmtInt(meta.account_count)} sublabel={`${fmtInt(meta.active_account_count)} active · ${fmtInt(meta.zero_tx_account_count)} zero-tx`} badge="Observed" />
        <MetricCard label="Counterparties" value={fmtInt(meta.counterparty_count)} sublabel="Bipartite CP_* namespace" badge="Observed" />
        <MetricCard label="Validation" value={meta.validation_status.toUpperCase()} sublabel={`Processing: ${meta.processing_status}`} badge="Integrity" />
      </div>

      <Card className="p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E8EBF0] pb-4">
          <div>
            <h2 className="text-base font-semibold text-[#171923]">{meta.display_name}</h2>
            <p className="mt-1 text-xs text-[#697386]">
              Logical source alias: <span className="mono font-medium">{meta.source_alias}</span>
              {" · "}Original raw CSV shards are referenced read-only without duplication.
            </p>
          </div>
          <button
            type="button"
            disabled={validating}
            onClick={() => void handleRevalidate()}
            className="inline-flex items-center gap-1.5 rounded bg-[#315EFB] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#2448D8] disabled:opacity-50"
          >
            <ShieldCheck className="h-4 w-4" />
            {validating ? "Validating…" : "Re-run Integrity Check"}
          </button>
        </div>

        <dl className="mt-4 grid grid-cols-1 gap-x-8 gap-y-3 text-xs sm:grid-cols-2">
          <div>
            <dt className="text-[#8792A2]">Dataset ID</dt>
            <dd className="mono mt-0.5 font-medium text-[#171923]">{meta.dataset_id}</dd>
          </div>
          <div>
            <dt className="text-[#8792A2]">Transaction Date Range</dt>
            <dd className="mono mt-0.5 font-medium text-[#171923]">
              {meta.min_timestamp ?? "—"} → {meta.max_timestamp ?? "—"}
            </dd>
          </div>
          <div>
            <dt className="text-[#8792A2]">Training / Unlabelled Test Split</dt>
            <dd className="mono mt-0.5 font-medium text-[#171923]">
              {fmtInt(meta.train_account_count)} train · {fmtInt(meta.test_account_count)} test
            </dd>
          </div>
          <div>
            <dt className="text-[#8792A2]">Last Verified (UTC)</dt>
            <dd className="mono mt-0.5 font-medium text-[#171923]">{fmtDate(meta.updated_at)}</dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-[#8792A2]">Transactions Parquet SHA-256</dt>
            <dd className="mono mt-0.5 break-all rounded bg-[#F8F9FB] px-2.5 py-1.5 text-[11px] text-[#171923]">
              {meta.sha256_transactions ?? "—"}
            </dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-[#8792A2]">Account Features Parquet SHA-256</dt>
            <dd className="mono mt-0.5 break-all rounded bg-[#F8F9FB] px-2.5 py-1.5 text-[11px] text-[#171923]">
              {meta.sha256_features ?? "—"}
            </dd>
          </div>
        </dl>
      </Card>

      <Card className="p-5">
        <h3 className="text-sm font-semibold text-[#171923]">
          Data Quality & Coverage Summary
        </h3>
        <p className="mt-0.5 text-xs text-[#697386]">
          Visual breakdown of actual NFPC account coverage and train/test separation.
        </p>
        <div className="mt-4 space-y-4 text-xs">
          {(() => {
            const totalAcct = Math.max(1, meta.account_count);
            const activePct = ((meta.active_account_count / totalAcct) * 100).toFixed(1);
            const zeroPct = ((meta.zero_tx_account_count / totalAcct) * 100).toFixed(1);
            const trainPct = ((meta.train_account_count / totalAcct) * 100).toFixed(1);
            const testPct = ((meta.test_account_count / totalAcct) * 100).toFixed(1);
            return (
              <>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="font-medium text-[#171923]">
                      Account Activity Coverage ({fmtInt(meta.account_count)} total)
                    </span>
                    <span className="mono text-[#697386]">
                      {activePct}% active · {zeroPct}% zero-tx preserved
                    </span>
                  </div>
                  <div className="flex h-3 w-full overflow-hidden rounded-full bg-[#F1F3F7]">
                    <div
                      style={{ width: `${activePct}%` }}
                      className="bg-[#0D7A5F]"
                      title={`Active: ${fmtInt(meta.active_account_count)}`}
                    />
                    <div
                      style={{ width: `${zeroPct}%` }}
                      className="bg-[#F59E0B]"
                      title={`Zero-tx: ${fmtInt(meta.zero_tx_account_count)}`}
                    />
                  </div>
                </div>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span className="font-medium text-[#171923]">
                      Evaluation Split Separation (never blended)
                    </span>
                    <span className="mono text-[#697386]">
                      {trainPct}% train (cv_oof) · {testPct}% test (frozen)
                    </span>
                  </div>
                  <div className="flex h-3 w-full overflow-hidden rounded-full bg-[#F1F3F7]">
                    <div
                      style={{ width: `${trainPct}%` }}
                      className="bg-[#4338CA]"
                      title={`Train: ${fmtInt(meta.train_account_count)}`}
                    />
                    <div
                      style={{ width: `${testPct}%` }}
                      className="bg-[#315EFB]"
                      title={`Test: ${fmtInt(meta.test_account_count)}`}
                    />
                  </div>
                </div>
              </>
            );
          })()}
        </div>
      </Card>

      {validation && (
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-[#171923]">
            Latest Integrity Check ({validation.validation_status.toUpperCase()})
          </h3>
          <p className="mono text-[11px] text-[#8792A2]">{fmtDate(validation.checked_at)} UTC</p>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
            {Object.entries(validation.checks).map(([k, v]) => (
              <div key={k} className="rounded border border-[#E8EBF0] bg-[#F8F9FB] px-3 py-2">
                <p className="mono text-[10px] text-[#8792A2]">{k}</p>
                <p className="mono mt-0.5 text-sm font-semibold text-[#171923]">{fmtInt(v)}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
