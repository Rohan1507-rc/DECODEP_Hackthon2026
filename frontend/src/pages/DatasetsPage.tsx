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
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E5E3DE] pb-4">
          <div>
            <h2 className="text-base font-semibold text-[#181A1F]">{meta.display_name}</h2>
            <p className="mt-1 text-xs text-[#555B66]">
              Logical source alias: <span className="mono font-medium">{meta.source_alias}</span>
              {" · "}Original raw CSV shards are referenced read-only without duplication.
            </p>
          </div>
          <button
            type="button"
            disabled={validating}
            onClick={() => void handleRevalidate()}
            className="inline-flex items-center gap-1.5 rounded bg-[#1D4E89] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#163C6B] disabled:opacity-50"
          >
            <ShieldCheck className="h-4 w-4" />
            {validating ? "Validating…" : "Re-run Integrity Check"}
          </button>
        </div>

        <dl className="mt-4 grid grid-cols-1 gap-x-8 gap-y-3 text-xs sm:grid-cols-2">
          <div>
            <dt className="text-[#767D89]">Dataset ID</dt>
            <dd className="mono mt-0.5 font-medium text-[#181A1F]">{meta.dataset_id}</dd>
          </div>
          <div>
            <dt className="text-[#767D89]">Transaction Date Range</dt>
            <dd className="mono mt-0.5 font-medium text-[#181A1F]">
              {meta.min_timestamp ?? "—"} → {meta.max_timestamp ?? "—"}
            </dd>
          </div>
          <div>
            <dt className="text-[#767D89]">Training / Unlabelled Test Split</dt>
            <dd className="mono mt-0.5 font-medium text-[#181A1F]">
              {fmtInt(meta.train_account_count)} train · {fmtInt(meta.test_account_count)} test
            </dd>
          </div>
          <div>
            <dt className="text-[#767D89]">Last Verified (UTC)</dt>
            <dd className="mono mt-0.5 font-medium text-[#181A1F]">{fmtDate(meta.updated_at)}</dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-[#767D89]">Transactions Parquet SHA-256</dt>
            <dd className="mono mt-0.5 break-all rounded bg-[#FAF9F7] px-2.5 py-1.5 text-[11px] text-[#181A1F]">
              {meta.sha256_transactions ?? "—"}
            </dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-[#767D89]">Account Features Parquet SHA-256</dt>
            <dd className="mono mt-0.5 break-all rounded bg-[#FAF9F7] px-2.5 py-1.5 text-[11px] text-[#181A1F]">
              {meta.sha256_features ?? "—"}
            </dd>
          </div>
        </dl>
      </Card>

      {validation && (
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-[#181A1F]">
            Latest Integrity Check ({validation.validation_status.toUpperCase()})
          </h3>
          <p className="mono text-[11px] text-[#767D89]">{fmtDate(validation.checked_at)} UTC</p>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
            {Object.entries(validation.checks).map(([k, v]) => (
              <div key={k} className="rounded border border-[#ECEAE4] bg-[#FAF9F7] px-3 py-2">
                <p className="mono text-[10px] text-[#767D89]">{k}</p>
                <p className="mono mt-0.5 text-sm font-semibold text-[#181A1F]">{fmtInt(v)}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
