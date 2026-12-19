import { useCallback, useEffect, useState } from "react";
import { Download, Printer, Search } from "lucide-react";
import { api } from "../api/client";
import type { InvestigationReportResponse } from "../api/types";
import {
  Card,
  CaseStatusBadge,
  EmptyState,
  ErrorBlock,
  FactTag,
  LoadingBlock,
  ScoreBadge,
  SourceBadge,
} from "../components/ui";
import { fmtDate, fmtFeatureValue, fmtInr, fmtInt } from "../utils/format";

export function ReportsPage({
  accountId,
  onChangeAccount,
}: {
  accountId: string;
  onChangeAccount: (id: string) => void;
}) {
  const [input, setInput] = useState(accountId);
  const [report, setReport] = useState<InvestigationReportResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setInput(accountId);
  }, [accountId]);

  const load = useCallback(async () => {
    if (!accountId) return;
    setLoading(true);
    setError(null);
    try {
      setReport(await api.report(accountId));
    } catch (err) {
      setReport(null);
      setError(err instanceof Error ? err.message : "Failed to load investigation report.");
    } finally {
      setLoading(false);
    }
  }, [accountId]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="space-y-5">
      <Card className="no-print p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (input.trim()) onChangeAccount(input.trim());
            }}
            className="flex flex-1 items-center gap-2 min-w-[240px]"
          >
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#767D89]" />
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Enter Account ID for report (e.g. ACCT_000845)"
                className="mono w-full rounded border border-[#D6D3CC] bg-white py-1.5 pl-8 pr-3 text-xs focus:border-[#1D4E89] focus:outline-none"
              />
            </div>
            <button
              type="submit"
              className="rounded bg-[#1D4E89] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#163C6B]"
            >
              Build Report
            </button>
          </form>

          {report && (
            <div className="flex flex-wrap items-center gap-2">
              <a
                href={api.exportReportUrl(report.account_id, "md")}
                className="inline-flex items-center gap-1.5 rounded border border-[#D6D3CC] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
              >
                <Download className="h-3.5 w-3.5" /> Markdown
              </a>
              <a
                href={api.exportReportUrl(report.account_id, "json")}
                className="inline-flex items-center gap-1.5 rounded border border-[#D6D3CC] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
              >
                <Download className="h-3.5 w-3.5" /> JSON
              </a>
              <a
                href={api.exportReportUrl(report.account_id, "csv")}
                className="inline-flex items-center gap-1.5 rounded border border-[#D6D3CC] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
              >
                <Download className="h-3.5 w-3.5" /> CSV
              </a>
              <button
                type="button"
                onClick={() => window.print()}
                className="inline-flex items-center gap-1.5 rounded border border-[#D6D3CC] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
              >
                <Printer className="h-3.5 w-3.5" /> Print
              </button>
            </div>
          )}
        </div>
      </Card>

      {error && <ErrorBlock message={error} onRetry={load} />}
      {!accountId ? (
        <EmptyState
          title="No account selected"
          description="Enter an account ID above or open a report directly from Account Investigation."
        />
      ) : loading ? (
        <LoadingBlock label="Assembling evidence-based report…" />
      ) : report ? (
        <Card className="space-y-6 p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E5E3DE] pb-4">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#1D4E89]">
                MULEGUARD AI · Evidence-Based Investigation Dossier
              </p>
              <h2 className="mono mt-1 text-2xl font-semibold text-[#181A1F]">
                {report.account_id}
              </h2>
              <p className="mt-1 text-xs text-[#555B66]">
                Generated {fmtDate(report.generated_at)} UTC · Dataset{" "}
                <span className="mono">{report.dataset_id}</span> (
                <span className="mono">{report.dataset_fingerprint ?? "n/a"}</span>)
              </p>
            </div>
            <div className="flex flex-col items-end gap-1.5 text-xs">
              <div className="flex items-center gap-2">
                <ScoreBadge score={report.model_score} />
                <SourceBadge source={report.prediction_source} />
                <CaseStatusBadge status={report.case.status} />
              </div>
              <p className="text-[11px] text-[#767D89]">
                {report.score_display_label} · Model{" "}
                <span className="mono">{report.model_id ?? "none"}</span>
              </p>
            </div>
          </div>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-[#181A1F]">Supporting Evidence</h3>
            <div className="space-y-2">
              {report.evidence.map((ev, i) => (
                <div key={i} className="rounded border border-[#ECEAE4] bg-[#FAF9F7] p-3 text-xs">
                  <div className="flex items-center gap-2">
                    <FactTag type={ev.fact_type} />
                    <span className="font-semibold text-[#181A1F]">{ev.title}</span>
                  </div>
                  <p className="mt-1 text-[#555B66]">{ev.detail}</p>
                </div>
              ))}
            </div>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-[#181A1F]">
              Measured Account Features vs Population
            </h3>
            <div className="overflow-x-auto rounded border border-[#E5E3DE]">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#E5E3DE] bg-[#FAF9F7] text-[10px] uppercase text-[#555B66]">
                  <tr>
                    <th className="px-3 py-2">Feature</th>
                    <th className="px-3 py-2 text-right">Measured</th>
                    <th className="px-3 py-2 text-right">Pop. Median</th>
                    <th className="px-3 py-2 text-right">Pop. P90</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ECEAE4]">
                  {report.feature_comparisons.map((f) => (
                    <tr key={f.feature}>
                      <td className="px-3 py-1.5">
                        {f.label} <span className="mono text-[10px] text-[#767D89]">({f.feature})</span>
                      </td>
                      <td className="mono px-3 py-1.5 text-right font-medium">
                        {fmtFeatureValue(f.value, f.unit)}
                      </td>
                      <td className="mono px-3 py-1.5 text-right text-[#767D89]">
                        {fmtFeatureValue(f.population_median, f.unit)}
                      </td>
                      <td className="mono px-3 py-1.5 text-right text-[#767D89]">
                        {fmtFeatureValue(f.population_p90, f.unit)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-[#181A1F]">
              Top Bipartite Counterparty Relationships
            </h3>
            <div className="overflow-x-auto rounded border border-[#E5E3DE]">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#E5E3DE] bg-[#FAF9F7] text-[10px] uppercase text-[#555B66]">
                  <tr>
                    <th className="px-3 py-2">Counterparty</th>
                    <th className="px-3 py-2">Direction</th>
                    <th className="px-3 py-2 text-right">Txns</th>
                    <th className="px-3 py-2 text-right">Credit (INR)</th>
                    <th className="px-3 py-2 text-right">Debit (INR)</th>
                    <th className="px-3 py-2 text-right">Shared Accts</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ECEAE4]">
                  {report.top_counterparties.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-3 py-4 text-center text-[#767D89]">
                        No counterparty relationships recorded.
                      </td>
                    </tr>
                  ) : (
                    report.top_counterparties.map((cp) => (
                      <tr key={cp.counterparty_id}>
                        <td className="mono px-3 py-1.5">{cp.counterparty_id}</td>
                        <td className="px-3 py-1.5">{cp.direction}</td>
                        <td className="mono px-3 py-1.5 text-right">{fmtInt(cp.txn_count)}</td>
                        <td className="mono px-3 py-1.5 text-right">{fmtInr(cp.gross_credit_inr)}</td>
                        <td className="mono px-3 py-1.5 text-right">{fmtInr(cp.gross_debit_inr)}</td>
                        <td className="mono px-3 py-1.5 text-right">{fmtInt(cp.shared_account_count)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section>
            <h3 className="mb-2 text-sm font-semibold text-[#181A1F]">Investigator Notes</h3>
            {report.notes.length === 0 ? (
              <p className="text-xs text-[#767D89]">No investigator notes recorded.</p>
            ) : (
              <ul className="space-y-2">
                {report.notes.map((n) => (
                  <li key={n.note_id} className="rounded border border-[#ECEAE4] bg-[#FAF9F7] p-3 text-xs">
                    <p className="text-[#181A1F]">{n.body}</p>
                    <p className="mono mt-1 text-[10px] text-[#767D89]">
                      {n.author} · {fmtDate(n.created_at)}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="border-t border-[#E5E3DE] pt-4">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-[#555B66]">
              Model Limitations &amp; Disclaimers
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-[#555B66]">
              {report.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </section>
        </Card>
      ) : null}
    </div>
  );
}
