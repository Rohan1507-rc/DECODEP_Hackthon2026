import { useCallback, useEffect, useState } from "react";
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
import { ChevronLeft, ChevronRight, FileText, Network, Search } from "lucide-react";
import { api } from "../api/client";
import { intelligenceApi } from "../api/intelligenceClient";
import type { CaseHistoryEvent } from "../api/intelligenceTypes";
import type {
  AccountDossierResponse,
  CaseStatus,
  TransactionListResponse,
} from "../api/types";
import {
  Card,
  EmptyState,
  ErrorBlock,
  FactTag,
  LoadingBlock,
  MetricCard,
  ScoreBadge,
  SourceBadge,
} from "../components/ui";
import { sanitizeSeries } from "../utils/chartData";
import { fmtDate, fmtFeatureValue, fmtInr, fmtInrCompact, fmtInt } from "../utils/format";

export function AccountInvestigationPage({
  accountId,
  onChangeAccount,
  onOpenNetwork,
  onOpenReport,
}: {
  accountId: string;
  onChangeAccount: (id: string) => void;
  onOpenNetwork: (id: string) => void;
  onOpenReport: (id: string) => void;
}) {
  const [searchInput, setSearchInput] = useState(accountId);
  const [dossier, setDossier] = useState<AccountDossierResponse | null>(null);
  const [txData, setTxData] = useState<TransactionListResponse | null>(null);
  const [txOffset, setTxOffset] = useState(0);
  const [txRevFilter, setTxRevFilter] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [caseStatus, setCaseStatus] = useState<CaseStatus>("open");
  const [savingCase, setSavingCase] = useState(false);
  const [noteText, setNoteText] = useState("");
  const [savingNote, setSavingNote] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [caseHistory, setCaseHistory] = useState<CaseHistoryEvent[]>([]);

  useEffect(() => {
    setSearchInput(accountId);
    setTxOffset(0);
  }, [accountId]);

  const loadDossier = useCallback(async () => {
    if (!accountId) return;
    setLoading(true);
    setError(null);
    setFeedback(null);
    try {
      const d = await api.accountDossier(accountId);
      setDossier(d);
      setCaseStatus(d.case.status);
    } catch (err) {
      setDossier(null);
      setError(err instanceof Error ? err.message : "Failed to load account dossier.");
    } finally {
      setLoading(false);
    }
  }, [accountId]);

  const loadTx = useCallback(async () => {
    if (!accountId) return;
    try {
      const t = await api.accountTransactions({
        accountId,
        limit: 15,
        offset: txOffset,
        isReversal: txRevFilter || undefined,
        sortDir: "desc",
      });
      setTxData(t);
    } catch {
      setTxData(null);
    }
  }, [accountId, txOffset, txRevFilter]);

  const loadCaseHistory = useCallback(async () => {
    if (!accountId) return;
    try {
      const h = await intelligenceApi.caseHistory(accountId);
      setCaseHistory(Array.isArray(h?.events) ? h.events : []);
    } catch {
      setCaseHistory([]);
    }
  }, [accountId]);

  useEffect(() => {
    void loadDossier();
    void loadCaseHistory();
  }, [loadDossier, loadCaseHistory]);

  useEffect(() => {
    void loadTx();
  }, [loadTx]);

  const handleStatusSave = async (next: CaseStatus) => {
    if (!dossier) return;
    setSavingCase(true);
    setFeedback(null);
    try {
      const updated = await api.updateCase(dossier.account_id, next);
      setCaseStatus(updated.status);
      setDossier({ ...dossier, case: updated });
      setFeedback(`Case status updated to "${updated.status}".`);
      void loadCaseHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update case status.");
    } finally {
      setSavingCase(false);
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dossier || !noteText.trim()) return;
    setSavingNote(true);
    setFeedback(null);
    try {
      const created = await api.addNote(dossier.account_id, noteText.trim());
      setDossier({ ...dossier, notes: [created, ...dossier.notes] });
      setNoteText("");
      setFeedback("Investigator note saved.");
      void loadCaseHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save note.");
    } finally {
      setSavingNote(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Account Lookup Bar */}
      <Card className="p-3.5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (searchInput.trim()) onChangeAccount(searchInput.trim());
          }}
          className="flex flex-wrap items-center gap-2.5"
        >
          <div className="relative flex-1 min-w-[220px]">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#8792A2]" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Enter Account ID (e.g. ACCT_000845)"
              className="mono w-full rounded border border-[#D5DBE4] bg-white py-1.5 pl-8 pr-3 text-xs text-[#171923] focus:border-[#315EFB] focus:outline-none"
            />
          </div>
          <button
            type="submit"
            className="rounded bg-[#315EFB] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#2448D8]"
          >
            Load Account
          </button>
          {dossier && (
            <>
              <button
                type="button"
                onClick={() => onOpenNetwork(dossier.account_id)}
                className="inline-flex items-center gap-1.5 rounded border border-[#D5DBE4] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB]"
              >
                <Network className="h-3.5 w-3.5 text-[#315EFB]" />
                Open Network
              </button>
              <button
                type="button"
                onClick={() => onOpenReport(dossier.account_id)}
                className="inline-flex items-center gap-1.5 rounded border border-[#D5DBE4] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB]"
              >
                <FileText className="h-3.5 w-3.5 text-[#315EFB]" />
                Generate Report
              </button>
            </>
          )}
        </form>
      </Card>

      {error && <ErrorBlock message={error} onRetry={loadDossier} />}
      {feedback && (
        <div className="rounded border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-2 text-xs text-[#0D7A5F]">
          {feedback}
        </div>
      )}

      {!accountId ? (
        <EmptyState
          title="Select an account to investigate"
          description="Pick an account from Suspicious Accounts or enter an ACCT_* identifier above."
        />
      ) : loading ? (
        <LoadingBlock label={`Loading dossier for ${accountId}…`} />
      ) : dossier ? (
        <>
          {/* Header Dossier Card */}
          <Card className="p-5">
            <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="mono text-xl font-semibold text-[#171923]">
                    {dossier.account_id}
                  </h2>
                  <ScoreBadge score={dossier.model_score} />
                  <SourceBadge source={dossier.prediction_source} />
                  {!dossier.has_tx && (
                    <span className="rounded border border-[#E8EBF0] bg-[#F8F9FB] px-2 py-0.5 text-[11px] text-[#697386]">
                      Zero Transactions
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-xs text-[#697386]">
                  {dossier.split_role} · Customer:{" "}
                  <span className="mono">{dossier.customer_id ?? "—"}</span> · Model:{" "}
                  <span className="mono">{dossier.model_id ?? "none"}</span> ·{" "}
                  {dossier.score_display_label}
                </p>
              </div>
              <div className="flex flex-col items-start gap-1.5 lg:items-end">
                <div className="flex items-center gap-2">
                  <label htmlFor="case-status-select" className="text-xs font-medium text-[#697386]">
                    Case Status
                  </label>
                  <select
                    id="case-status-select"
                    value={caseStatus}
                    disabled={savingCase}
                    onChange={(e) => void handleStatusSave(e.target.value as CaseStatus)}
                    className="rounded border border-[#D5DBE4] bg-white px-2.5 py-1.5 text-xs font-medium text-[#171923]"
                  >
                    <option value="open">Open</option>
                    <option value="under_review">Under Investigation</option>
                    <option value="escalated">Escalated for Review</option>
                    <option value="insufficient_evidence">Insufficient Evidence</option>
                    <option value="cleared">Closed — No Further Action</option>
                  </select>
                </div>
                <span className="text-[10px] text-[#8792A2]">
                  Investigation status only — not a legal or guilt determination.
                </span>
              </div>
            </div>
          </Card>

          {/* Summary KPI Row */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <MetricCard label="Transactions" value={fmtInt(Number(dossier.summary.tx_cnt ?? 0))} badge="Measured" />
            <MetricCard label="Gross Inflow" value={fmtInrCompact(Number(dossier.summary.gross_credit_inr ?? 0))} sublabel="Excl. reversals" badge="INR" />
            <MetricCard label="Gross Outflow" value={fmtInrCompact(Number(dossier.summary.gross_debit_inr ?? 0))} sublabel="Excl. reversals" badge="INR" />
            <MetricCard label="Counterparties" value={fmtInt(Number(dossier.summary.distinct_cp_cnt ?? 0))} sublabel={`${fmtInt(Number(dossier.summary.two_hop_peer_acct_cnt ?? 0))} 2-hop peers`} badge="Bipartite" />
            <MetricCard label="Reversals" value={fmtInt(Number(dossier.summary.reversal_cnt ?? 0))} sublabel={fmtFeatureValue(dossier.summary.reversal_share, "ratio")} badge="Negative" />
          </div>

          {/* Structured Evidence Analysis: Positive, Counter, Missing */}
          {dossier.evidence_summary && (
            <Card className="p-5">
              <div className="mb-3">
                <h3 className="text-sm font-semibold text-[#171923]">
                  Structured Evidence Analysis
                </h3>
                <p className="text-xs text-[#697386]">
                  {dossier.evidence_summary.note}
                </p>
              </div>
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                {(
                  [
                    {
                      key: "positive_risk_evidence",
                      heading: "Positive Risk Evidence",
                      border: "border-[#FDE68A]",
                      bg: "bg-[#FFFBEB]",
                      badge: "text-[#B45309]",
                      items: dossier.evidence_summary.positive_risk_evidence,
                      empty: "No elevated risk indicators above 90th percentile.",
                    },
                    {
                      key: "counter_evidence",
                      heading: "Counter-Evidence (Mitigating Context)",
                      border: "border-[#A7F3D0]",
                      bg: "bg-[#ECFDF5]",
                      badge: "text-[#047857]",
                      items: dossier.evidence_summary.counter_evidence,
                      empty: "No mitigating historical signals recorded.",
                    },
                    {
                      key: "missing_or_insufficient_evidence",
                      heading: "Missing or Insufficient Evidence",
                      border: "border-[#CBD5E1]",
                      bg: "bg-[#F8FAFC]",
                      badge: "text-[#475569]",
                      items: dossier.evidence_summary.missing_or_insufficient_evidence,
                      empty: "No data completeness gaps flagged.",
                    },
                  ] as const
                ).map((bucket) => (
                  <div
                    key={bucket.key}
                    className={`rounded-lg border ${bucket.border} ${bucket.bg} p-3.5`}
                  >
                    <div className="mb-2.5 flex items-center justify-between gap-2">
                      <h4 className={`text-xs font-semibold ${bucket.badge}`}>
                        {bucket.heading}
                      </h4>
                      <span className="mono text-[11px] font-medium text-[#697386]">
                        {bucket.items.length}
                      </span>
                    </div>
                    {bucket.items.length === 0 ? (
                      <p className="text-xs text-[#697386]">{bucket.empty}</p>
                    ) : (
                      <div className="space-y-2">
                        {bucket.items.map((item, idx) => (
                          <div
                            key={`${bucket.key}-${item.metric_label}-${idx}`}
                            className="rounded border border-[#E8EBF0] bg-white p-2.5 text-xs"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-1.5">
                              <span className="font-semibold text-[#171923]">{item.title}</span>
                              <FactTag type={item.fact_type} />
                            </div>
                            <p className="mono mt-1 text-[11px] font-medium text-[#315EFB]">
                              {item.metric_label}: {item.metric_value}
                            </p>
                            <p className="mt-0.5 text-[11px] text-[#697386]">
                              {item.comparison_context}
                            </p>
                            <p className="mt-1 leading-relaxed text-[#475569]">{item.detail}</p>
                            <p className="mt-1 text-[11px] italic text-[#697386]">
                              {item.relevance}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          )}

          {/* Evidence: Measured Facts vs Interpretations */}
          <Card className="p-5">
            <h3 className="text-sm font-semibold text-[#171923]">
              Evidence &amp; Review Context
            </h3>
            <p className="mb-3 text-xs text-[#8792A2]">
              Measured database facts are strictly separated from derived investigative interpretations.
              A flagged score never proves criminal activity.
            </p>
            <div className="space-y-2.5">
              {dossier.evidence.map((ev, idx) => (
                <div
                  key={`${ev.title}-${idx}`}
                  className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <FactTag type={ev.fact_type} />
                    <span className="font-semibold text-[#171923]">{ev.title}</span>
                  </div>
                  <p className="mt-1 leading-relaxed text-[#697386]">{ev.detail}</p>
                </div>
              ))}
            </div>
          </Card>

          {/* Monthly Activity & Notes */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <Card className="p-4 lg:col-span-2">
              <h3 className="text-sm font-semibold text-[#171923]">
                Monthly Inflow / Outflow Activity (INR)
              </h3>
              <p className="mb-3 text-xs text-[#8792A2]">Gross credits and debits per month (excl. reversals)</p>
              {dossier.monthly_activity.length > 0 ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={sanitizeSeries(dossier.monthly_activity, [
                        "gross_credit_inr",
                        "gross_debit_inr",
                      ])}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
                      <XAxis dataKey="month" tick={{ fontSize: 10, fill: "#697386" }} />
                      <YAxis
                        tick={{ fontSize: 10, fill: "#697386" }}
                        tickFormatter={fmtInrCompact}
                      />
                      <Tooltip
                        formatter={(v: number, name: string) => [fmtInr(v), name]}
                        contentStyle={{ borderColor: "#E8EBF0", fontSize: 11, borderRadius: 6 }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="gross_credit_inr" name="Credit (INR)" fill="#315EFB" />
                      <Bar dataKey="gross_debit_inr" name="Debit (INR)" fill="#94A3B8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="py-16 text-center text-xs text-[#8792A2]">
                  No transaction activity recorded for this account.
                </p>
              )}
            </Card>

            <Card className="flex flex-col p-4">
              <h3 className="text-sm font-semibold text-[#171923]">Investigator Notes</h3>
              <form onSubmit={handleAddNote} className="mt-2 space-y-2">
                <textarea
                  value={noteText}
                  onChange={(e) => setNoteText(e.target.value)}
                  rows={3}
                  placeholder="Record factual observations (max 4,000 chars)…"
                  className="w-full rounded border border-[#D5DBE4] bg-white p-2 text-xs text-[#171923] focus:border-[#315EFB] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={savingNote || !noteText.trim()}
                  className="w-full rounded bg-[#315EFB] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2448D8] disabled:opacity-50"
                >
                  {savingNote ? "Saving…" : "Add Note"}
                </button>
              </form>
              <div className="mt-3 max-h-48 space-y-2 overflow-y-auto">
                {dossier.notes.length === 0 ? (
                  <p className="text-xs text-[#8792A2]">No notes yet.</p>
                ) : (
                  dossier.notes.map((n) => (
                    <div key={n.note_id} className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-2.5 text-xs">
                      <p className="text-[#171923]">{n.body}</p>
                      <p className="mono mt-1 text-[10px] text-[#8792A2]">
                        {n.author} · {fmtDate(n.created_at)}
                      </p>
                    </div>
                  ))
                )}
              </div>

              <div className="mt-4 border-t border-[#E8EBF0] pt-3">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-[#697386]">
                  Investigation Activity History ({caseHistory.length})
                </p>
                <div className="mt-2 max-h-36 space-y-1.5 overflow-y-auto text-[11px]">
                  {caseHistory.length === 0 ? (
                    <p className="text-[#8792A2]">No recorded case events yet.</p>
                  ) : (
                    caseHistory.map((ev) => (
                      <div
                        key={ev.event_id}
                        className="rounded border border-[#E8EBF0] bg-white px-2.5 py-1.5"
                      >
                        <div className="flex items-center justify-between gap-2 text-[10px] text-[#8792A2]">
                          <span className="mono font-semibold text-[#315EFB]">
                            {ev.event_type}
                          </span>
                          <span className="mono">{fmtDate(ev.created_at)}</span>
                        </div>
                        <p className="mt-0.5 text-[#171923]">{ev.summary}</p>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </Card>
          </div>

          {/* Connected Counterparties & Account Features */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card className="overflow-hidden">
              <div className="border-b border-[#E8EBF0] px-4 py-3">
                <h3 className="text-sm font-semibold text-[#171923]">Top Connected Counterparties</h3>
                <p className="text-xs text-[#8792A2]">Bipartite links (`ACCT_* ↔ CP_*`)</p>
              </div>
              {dossier.top_counterparties.length === 0 ? (
                <p className="p-6 text-center text-xs text-[#8792A2]">No counterparties.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#E8EBF0] bg-[#F8F9FB] text-[10px] uppercase text-[#697386]">
                      <tr>
                        <th className="px-3 py-2">Counterparty</th>
                        <th className="px-3 py-2">Dir</th>
                        <th className="px-3 py-2 text-right">Txns</th>
                        <th className="px-3 py-2 text-right">Shared Accts</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E8EBF0]">
                      {dossier.top_counterparties.map((cp) => (
                        <tr key={cp.counterparty_id}>
                          <td className="mono px-3 py-2 text-[#171923]">{cp.counterparty_id}</td>
                          <td className="px-3 py-2 text-[#697386]">{cp.direction}</td>
                          <td className="mono px-3 py-2 text-right">{fmtInt(cp.txn_count)}</td>
                          <td className="mono px-3 py-2 text-right">{fmtInt(cp.shared_account_count)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>

            <Card className="overflow-hidden">
              <div className="border-b border-[#E8EBF0] px-4 py-3">
                <h3 className="text-sm font-semibold text-[#171923]">Measured Account Features</h3>
                <p className="text-xs text-[#8792A2]">Compared to active-account population median &amp; p90</p>
              </div>
              <div className="max-h-80 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-[#E8EBF0] bg-[#F8F9FB] text-[10px] uppercase text-[#697386]">
                    <tr>
                      <th className="px-3 py-2">Feature</th>
                      <th className="px-3 py-2 text-right">Value</th>
                      <th className="px-3 py-2 text-right">Median</th>
                      <th className="px-3 py-2 text-right">P90</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E8EBF0]">
                    {dossier.feature_comparisons.map((f) => (
                      <tr key={f.feature}>
                        <td className="px-3 py-1.5">
                          <p className="text-[#171923]">{f.label}</p>
                          <p className="mono text-[10px] text-[#8792A2]">{f.feature}</p>
                        </td>
                        <td className="mono px-3 py-1.5 text-right font-medium text-[#171923]">
                          {fmtFeatureValue(f.value, f.unit)}
                        </td>
                        <td className="mono px-3 py-1.5 text-right text-[#8792A2]">
                          {fmtFeatureValue(f.population_median, f.unit)}
                        </td>
                        <td className="mono px-3 py-1.5 text-right text-[#8792A2]">
                          {fmtFeatureValue(f.population_p90, f.unit)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>

          {/* Transaction Ledger */}
          <Card className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E8EBF0] px-4 py-3">
              <div>
                <h3 className="text-sm font-semibold text-[#171923]">Transaction Ledger (INR)</h3>
                <p className="text-xs text-[#8792A2]">Negative reversal rows are explicitly flagged</p>
              </div>
              <select
                aria-label="Filter reversals"
                value={txRevFilter}
                onChange={(e) => {
                  setTxRevFilter(e.target.value);
                  setTxOffset(0);
                }}
                className="rounded border border-[#D5DBE4] bg-white px-2.5 py-1 text-xs"
              >
                <option value="">All Entries</option>
                <option value="true">Reversals Only</option>
                <option value="false">Non-Reversals Only</option>
              </select>
            </div>
            {!txData || txData.items.length === 0 ? (
              <p className="p-6 text-center text-xs text-[#8792A2]">No matching transactions.</p>
            ) : (
              <>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#E8EBF0] bg-[#F8F9FB] text-[10px] uppercase text-[#697386]">
                      <tr>
                        <th className="px-3 py-2">Timestamp</th>
                        <th className="px-3 py-2">Txn ID</th>
                        <th className="px-3 py-2">Type</th>
                        <th className="px-3 py-2">Channel</th>
                        <th className="px-3 py-2">Counterparty</th>
                        <th className="px-3 py-2 text-right">Amount (INR)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E8EBF0]">
                      {txData.items.map((tx) => (
                        <tr key={tx.transaction_id} className={tx.is_reversal ? "bg-[#FFFBEB]/60" : ""}>
                          <td className="mono px-3 py-2 text-[#697386]">
                            {tx.transaction_timestamp.slice(0, 19)}
                          </td>
                          <td className="mono px-3 py-2 text-[#171923]">{tx.transaction_id}</td>
                          <td className="px-3 py-2">
                            <span className="mono rounded border border-[#E8EBF0] px-1.5 py-0.5 text-[10px]">
                              {tx.txn_type}
                            </span>
                            {tx.is_reversal && (
                              <span className="ml-1.5 rounded border border-[#FDE68A] bg-[#FFFBEB] px-1 py-0.5 text-[10px] font-medium text-[#B45309]">
                                REV
                              </span>
                            )}
                          </td>
                          <td className="mono px-3 py-2 text-[#697386]">{tx.channel}</td>
                          <td className="mono px-3 py-2 text-[#697386]">{tx.counterparty_id}</td>
                          <td className="mono px-3 py-2 text-right font-medium text-[#171923]">
                            {tx.amount.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="flex items-center justify-between border-t border-[#E8EBF0] bg-[#F8F9FB] px-4 py-2 text-xs text-[#697386]">
                  <span>
                    {fmtInt(txOffset + 1)}–{fmtInt(Math.min(txOffset + 15, txData.total))} of{" "}
                    {fmtInt(txData.total)}
                  </span>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      disabled={txOffset === 0}
                      onClick={() => setTxOffset(Math.max(0, txOffset - 15))}
                      className="inline-flex items-center gap-1 rounded border border-[#D5DBE4] bg-white px-2 py-1 disabled:opacity-40"
                    >
                      <ChevronLeft className="h-3 w-3" /> Prev
                    </button>
                    <button
                      type="button"
                      disabled={txOffset + 15 >= txData.total}
                      onClick={() => setTxOffset(txOffset + 15)}
                      className="inline-flex items-center gap-1 rounded border border-[#D5DBE4] bg-white px-2 py-1 disabled:opacity-40"
                    >
                      Next <ChevronRight className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              </>
            )}
          </Card>
        </>
      ) : null}
    </div>
  );
}
