import { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { api } from "../api/client";
import type { AccountListResponse, PredictionSource } from "../api/types";
import {
  Card,
  CaseStatusBadge,
  EmptyState,
  ErrorBlock,
  LoadingBlock,
  ScoreBadge,
  SourceBadge,
} from "../components/ui";
import { fmtInt } from "../utils/format";

const PAGE_SIZE = 25;

export function SuspiciousAccountsPage({
  onSelectAccount,
}: {
  onSelectAccount: (accountId: string) => void;
}) {
  const [source, setSource] = useState<PredictionSource>("frozen_baseline_v1");
  const [query, setQuery] = useState("");
  const [appliedQuery, setAppliedQuery] = useState("");
  const [caseStatus, setCaseStatus] = useState("");
  const [hasTx, setHasTx] = useState("");
  const [sortBy, setSortBy] = useState("model_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [offset, setOffset] = useState(0);
  const [auditMode, setAuditMode] = useState(false);

  const [data, setData] = useState<AccountListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.accounts({
        predictionSource: source,
        q: appliedQuery || undefined,
        caseStatus: caseStatus || undefined,
        hasTx: hasTx || undefined,
        sortBy,
        sortDir,
        limit: PAGE_SIZE,
        offset,
        confirmAuditMode: source === "cv_oof" && auditMode,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load accounts.");
    } finally {
      setLoading(false);
    }
  }, [source, appliedQuery, caseStatus, hasTx, sortBy, sortDir, offset, auditMode]);

  useEffect(() => {
    void load();
  }, [load]);

  const switchSource = (next: PredictionSource) => {
    setSource(next);
    setOffset(0);
    if (next !== "cv_oof") setAuditMode(false);
  };

  const handleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
    setOffset(0);
  };

  const pageStart = offset + 1;
  const pageEnd = Math.min(offset + PAGE_SIZE, data?.total ?? 0);

  return (
    <div className="space-y-4">
      {/* Explicit Prediction Source Separation Tabs */}
      <div className="flex flex-col gap-3 rounded-md border border-[#E8EBF0] bg-white p-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-wider text-[#697386]">
            Prediction Source (Separated — Never Silently Combined)
          </p>
          <div className="mt-2 inline-flex rounded-md border border-[#D5DBE4] bg-[#F8F9FB] p-0.5">
            <button
              type="button"
              onClick={() => switchSource("frozen_baseline_v1")}
              className={`rounded px-3 py-1.5 text-xs font-medium ${
                source === "frozen_baseline_v1"
                  ? "bg-white text-[#315EFB] shadow-xs"
                  : "text-[#697386] hover:text-[#171923]"
              }`}
            >
              Unlabelled Test Accounts (frozen_baseline_v1)
            </button>
            <button
              type="button"
              onClick={() => switchSource("cv_oof")}
              className={`rounded px-3 py-1.5 text-xs font-medium ${
                source === "cv_oof"
                  ? "bg-white text-[#3730A3] shadow-xs"
                  : "text-[#697386] hover:text-[#171923]"
              }`}
            >
              Training / Eval Reference (cv_oof)
            </button>
          </div>
        </div>

        {source === "cv_oof" && (
          <label className="flex cursor-pointer items-center gap-2 rounded border border-[#E8EBF0] bg-[#F8F9FB] px-3 py-2 text-xs text-[#697386]">
            <input
              type="checkbox"
              checked={auditMode}
              onChange={(e) => setAuditMode(e.target.checked)}
              className="accent-[#315EFB]"
            />
            <span>Show Audit Reference Labels (train only)</span>
          </label>
        )}
      </div>

      {source === "cv_oof" && auditMode && (
        <div className="rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-4 py-2 text-xs font-semibold text-[#B45309]">
          AUDIT REFERENCE — NOT A MODEL PREDICTION. Ground-truth training labels are shown
          strictly for error-analysis audit; test labels are never exposed.
        </div>
      )}

      {/* Search & Filters */}
      <Card className="p-3.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setAppliedQuery(query.trim());
              setOffset(0);
            }}
            className="flex flex-1 items-center gap-2 min-w-[220px]"
          >
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#8792A2]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search Account ID (e.g. ACCT_000845)"
                className="w-full rounded border border-[#D5DBE4] bg-white py-1.5 pl-8 pr-3 text-xs text-[#171923] focus:border-[#315EFB] focus:outline-none"
              />
            </div>
            <button
              type="submit"
              className="rounded border border-[#D5DBE4] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB]"
            >
              Search
            </button>
          </form>

          <select
            aria-label="Filter by investigation status"
            value={caseStatus}
            onChange={(e) => {
              setCaseStatus(e.target.value);
              setOffset(0);
            }}
            className="rounded border border-[#D5DBE4] bg-white px-2.5 py-1.5 text-xs text-[#171923]"
          >
            <option value="">All Statuses</option>
            <option value="open">Open</option>
            <option value="under_review">Under Review</option>
            <option value="escalated">Escalated</option>
            <option value="cleared">Cleared</option>
          </select>

          <select
            aria-label="Filter by transaction activity"
            value={hasTx}
            onChange={(e) => {
              setHasTx(e.target.value);
              setOffset(0);
            }}
            className="rounded border border-[#D5DBE4] bg-white px-2.5 py-1.5 text-xs text-[#171923]"
          >
            <option value="">All Activity</option>
            <option value="true">Has Transactions</option>
            <option value="false">Zero Transactions</option>
          </select>
        </div>
      </Card>

      {error && <ErrorBlock message={error} onRetry={load} />}
      {loading ? (
        <LoadingBlock label="Querying ranked accounts…" />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No accounts match the current filters"
          description="Try clearing the search query, changing the case status filter, or ensuring a detection run has completed."
        />
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#E8EBF0] bg-[#F8F9FB] text-[11px] uppercase tracking-wide text-[#697386]">
                <tr>
                  <th className="px-4 py-2.5">
                    <button type="button" onClick={() => handleSort("account_id")} className="hover:text-[#171923]">
                      Account ID
                    </button>
                  </th>
                  <th className="px-4 py-2.5">
                    <button type="button" onClick={() => handleSort("model_score")} className="hover:text-[#171923]">
                      Model Score (Uncalibrated)
                    </button>
                  </th>
                  <th className="px-4 py-2.5">Prediction Source</th>
                  <th className="px-4 py-2.5">Evaluation Split</th>
                  <th className="px-4 py-2.5 text-right">
                    <button type="button" onClick={() => handleSort("tx_cnt")} className="hover:text-[#171923]">
                      Transactions
                    </button>
                  </th>
                  <th className="px-4 py-2.5 text-right">
                    <button type="button" onClick={() => handleSort("distinct_cp_cnt")} className="hover:text-[#171923]">
                      Counterparties
                    </button>
                  </th>
                  <th className="px-4 py-2.5">Status</th>
                  {source === "cv_oof" && auditMode && (
                    <th className="px-4 py-2.5 text-[#B45309]">Audit Ref</th>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8EBF0]">
                {data.items.map((item) => (
                  <tr
                    key={item.account_id}
                    onClick={() => onSelectAccount(item.account_id)}
                    className="cursor-pointer hover:bg-[#EEF2FF]/50"
                  >
                    <td className="mono px-4 py-2.5 font-medium text-[#315EFB]">
                      {item.account_id}
                      {!item.has_tx && (
                        <span className="ml-2 rounded border border-[#E8EBF0] bg-[#F8F9FB] px-1 py-0.5 font-sans text-[10px] font-normal text-[#8792A2]">
                          0 tx
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5">
                      <ScoreBadge score={item.model_score} />
                    </td>
                    <td className="px-4 py-2.5">
                      <SourceBadge source={item.prediction_source} />
                    </td>
                    <td className="px-4 py-2.5 text-[11px] text-[#697386]">{item.split_role}</td>
                    <td className="mono px-4 py-2.5 text-right text-[#171923]">
                      {fmtInt(item.tx_cnt)}
                    </td>
                    <td className="mono px-4 py-2.5 text-right text-[#171923]">
                      {fmtInt(item.distinct_cp_cnt)}
                    </td>
                    <td className="px-4 py-2.5">
                      <CaseStatusBadge status={item.case_status} />
                    </td>
                    {source === "cv_oof" && auditMode && (
                      <td className="px-4 py-2.5">
                        {item.audit_is_mule !== null && item.audit_is_mule !== undefined ? (
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                              item.audit_is_mule === 1
                                ? "border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]"
                                : "border-[#E8EBF0] bg-[#F8F9FB] text-[#697386]"
                            }`}
                          >
                            {item.audit_is_mule === 1 ? "Mule (ref)" : "Legit (ref)"}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between border-t border-[#E8EBF0] bg-[#F8F9FB] px-4 py-2.5 text-xs text-[#697386]">
            <span>
              Showing <span className="mono font-medium">{fmtInt(pageStart)}</span>–
              <span className="mono font-medium">{fmtInt(pageEnd)}</span> of{" "}
              <span className="mono font-medium">{fmtInt(data.total)}</span> accounts
              {data.model_id ? ` · ${data.model_id}` : ""}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                className="inline-flex items-center gap-1 rounded border border-[#D5DBE4] bg-white px-2.5 py-1 hover:bg-[#F8F9FB] disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= data.total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
                className="inline-flex items-center gap-1 rounded border border-[#D5DBE4] bg-white px-2.5 py-1 hover:bg-[#F8F9FB] disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
