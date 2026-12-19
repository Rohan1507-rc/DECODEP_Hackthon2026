import { useEffect, useState } from "react";
import { intelligenceApi } from "../api/intelligenceClient";
import type { BenchmarksSummaryResponse } from "../api/intelligenceTypes";
import { Card, LoadingBlock } from "./ui";

const fmtStat = (s?: { mean: number; std: number } | null, pct = false) => {
  if (!s) return "—";
  return pct
    ? `${(s.mean * 100).toFixed(1)}% ± ${(s.std * 100).toFixed(1)}%`
    : `${s.mean.toFixed(4)} ± ${s.std.toFixed(4)}`;
};

export function BenchmarksComparisonPanel() {
  const [data, setData] = useState<BenchmarksSummaryResponse | null>(null);
  const [tier, setTier] = useState<"min_shared_cp_3" | "min_shared_cp_2">("min_shared_cp_3");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    intelligenceApi
      .benchmarks()
      .then((res) => {
        if (active) setData(res);
      })
      .catch(() => {
        if (active) setData(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <LoadingBlock label="Loading reproducible benchmark comparisons…" />;
  if (!data || !data.available) {
    return (
      <div className="rounded-lg border border-dashed border-[#D5DBE4] bg-white p-5 text-center text-xs text-[#697386]">
        Benchmark JSON artifacts not present in this environment.
      </div>
    );
  }

  const tierObj = data.counterparty_similarity?.tiers?.[tier];

  return (
    <div className="space-y-5">
      <Card className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#171923]">
              ML Model Baseline Comparison (5-Fold Customer-Grouped CV)
            </h3>
            <p className="text-xs text-[#697386]">
              Identical StratifiedGroupKFold(customer_id) splits across{" "}
              {data.protocol?.train_accounts?.toLocaleString("en-IN") ?? "24,023"} training accounts
              ({data.protocol?.train_positives ?? 263} mules)
            </p>
          </div>
          <span className="rounded-full border border-[#A7F3D0] bg-[#ECFDF5] px-2.5 py-0.5 text-[10.5px] font-semibold text-[#0D7A5F]">
            REPRODUCIBLE BENCHMARK
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#E8EBF0] text-[#697386]">
                <th className="py-2 pr-3">Model / Baseline</th>
                <th className="py-2 pr-3">Fold Mean ROC-AUC</th>
                <th className="py-2 pr-3">Fold Mean PR-AUC</th>
                <th className="py-2 pr-3">Fold Top 1% Rec</th>
                <th className="py-2 pr-3">Fold Top 1% Prec</th>
                <th className="py-2 pr-3">Pooled OOF ROC / PR</th>
                <th className="py-2">Pooled Top 240 (Mules)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E8EBF0]">
              {data.model_comparison.map((m) => (
                <tr key={m.model_key} className="hover:bg-[#F8F9FB]">
                  <td className="py-2.5 pr-3">
                    <p className="font-semibold text-[#171923]">{m.display_name}</p>
                    <p className="text-[11px] text-[#8792A2]">{m.role}</p>
                  </td>
                  <td className="mono py-2.5 pr-3">{fmtStat(m.roc_auc)}</td>
                  <td className="mono py-2.5 pr-3 font-semibold text-[#315EFB]">
                    {fmtStat(m.pr_auc)}
                  </td>
                  <td className="mono py-2.5 pr-3">{fmtStat(m.recall_at_1pct, true)}</td>
                  <td className="mono py-2.5 pr-3">{fmtStat(m.precision_at_1pct, true)}</td>
                  <td className="mono py-2.5 pr-3">
                    {m.pooled_oof_roc_auc != null && m.pooled_oof_pr_auc != null
                      ? `${m.pooled_oof_roc_auc.toFixed(4)} / ${m.pooled_oof_pr_auc.toFixed(4)}`
                      : "—"}
                  </td>
                  <td className="mono py-2.5">
                    {m.pooled_top_240
                      ? `${m.pooled_top_240.mules_identified} / 240 (${(
                          m.pooled_top_240.precision * 100
                        ).toFixed(1)}%)`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-[11px] text-[#697386]">
          <strong>Metric note:</strong> Fold Mean ± Std averages across 5 validation folds (~48
          accounts/fold in Top 1%); Pooled OOF evaluates all 24,023 concatenated training accounts
          (Top 240 = ~1%). Rules Heuristic uses fixed unfitted domain thresholds with deterministic{" "}
          <span className="mono">(-score, account_id)</span> tie-breaking.
        </p>
      </Card>

      {tierObj && (
        <Card className="p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-[#171923]">
                Counterparty Similarity Comparison (Fixed Investigation Budgets)
              </h3>
              <p className="text-xs text-[#697386]">
                Evaluated on the same bipartite backbone against all 263 labelled training mules
              </p>
            </div>
            <div className="inline-flex rounded-md border border-[#E8EBF0] bg-[#F8F9FB] p-0.5 text-xs">
              {(["min_shared_cp_3", "min_shared_cp_2"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setTier(t)}
                  className={`rounded px-2.5 py-1 font-medium ${
                    tier === t ? "bg-white text-[#315EFB] shadow-xs" : "text-[#697386]"
                  }`}
                >
                  {t === "min_shared_cp_3" ? "≥3 Shared CP" : "≥2 Shared CP"}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#E8EBF0] text-[#697386]">
                  <th className="py-2 pr-3">Similarity Metric</th>
                  <th className="py-2 pr-3">Top 20 Clusters (Mules / Train)</th>
                  <th className="py-2 pr-3">Top 100 Accts (Prec · Lift)</th>
                  <th className="py-2">Top 240 Accts (Mules · Recall/263 · Lift)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E8EBF0]">
                {Object.entries(tierObj.metrics).map(([metric, stats]) => (
                  <tr key={metric} className="hover:bg-[#F8F9FB]">
                    <td className="mono py-2 pr-3 font-semibold text-[#171923]">{metric}</td>
                    <td className="mono py-2 pr-3">
                      {stats.top_20_clusters.mules_identified} /{" "}
                      {stats.top_20_clusters.train_accounts_reviewed} (
                      {(stats.top_20_clusters.precision * 100).toFixed(1)}%)
                    </td>
                    <td className="mono py-2 pr-3">
                      {(stats.top_100_accounts.precision * 100).toFixed(1)}% ·{" "}
                      {stats.top_100_accounts.lift.toFixed(1)}×
                    </td>
                    <td className="mono py-2">
                      {stats.top_240_accounts.mules_identified} ·{" "}
                      {(stats.top_240_accounts.recall_of_263 * 100).toFixed(1)}% ·{" "}
                      {stats.top_240_accounts.lift.toFixed(1)}×
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-[11px] text-[#697386]">
            Denominators are strictly labelled training accounts (263 total mules; only 41 train
            accounts exist in ≥3 Shared CP). A 1-mule difference (e.g. 15/35 vs 16/32) does not
            establish statistical superiority. Graph ranking is used for cluster corroboration and
            explainability, not as a replacement for supervised ML.
          </p>
        </Card>
      )}

      {data.counterparty_similarity?.ml_vs_graph_overlap && (
        <Card className="p-5">
          {(() => {
            const ov = data.counterparty_similarity!.ml_vs_graph_overlap!;
            return (
              <>
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[#171923]">
                      ML vs Graph Overlap (Top 240 Budget · Same {ov.eligible_population.toLocaleString("en-IN")} Train Accounts)
                    </h3>
                    <p className="text-xs text-[#697386]">
                      {ov.ml_model} vs {ov.graph_method} — {ov.accounts_in_both} accounts appear in both lists
                    </p>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    ["ML Mules (Top 240)", `${ov.mules_by_ml} (${(ov.ml_metrics.precision * 100).toFixed(1)}%)`],
                    ["Graph Mules (Top 240)", `${ov.mules_by_graph} (${(ov.graph_metrics.precision * 100).toFixed(1)}%)`],
                    ["Overlap (Both)", `${ov.mules_by_both} mules / ${ov.accounts_in_both} accts`],
                    ["Only ML / Only Graph", `${ov.mules_only_by_ml} / ${ov.mules_only_by_graph}`],
                    ["Combined Unique Mules", `${ov.combined_unique_mules} / ${ov.total_labelled_mules}`],
                    ["Combined Recall / Lift", `${(ov.combined_metrics.recall_of_263 * 100).toFixed(1)}% · ${ov.combined_metrics.lift.toFixed(1)}×`],
                  ].map(([lbl, val]) => (
                    <div key={lbl} className="rounded-lg border border-[#E8EBF0] bg-[#F8F9FB] p-3">
                      <p className="text-[10px] font-semibold uppercase tracking-wide text-[#697386]">
                        {lbl}
                      </p>
                      <p className="mono mt-1 text-sm font-semibold text-[#171923]">{val}</p>
                    </div>
                  ))}
                </div>
              </>
            );
          })()}
        </Card>
      )}

      <Card className="p-5">
        <h3 className="text-sm font-semibold text-[#171923]">
          Scientific Validity & Leakage Disclosures
        </h3>
        <div className="mt-3 grid gap-3 text-xs sm:grid-cols-2">
          {data.scientific_validity_disclosures.map((d) => (
            <div key={d.topic} className="rounded-lg border border-[#E8EBF0] bg-[#F8F9FB] p-3">
              <p className="font-semibold text-[#171923]">{d.topic}</p>
              <p className="mt-1 leading-relaxed text-[#697386]">{d.finding}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
