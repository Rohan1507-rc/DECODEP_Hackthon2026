import { useEffect, useState } from "react";
import { intelligenceApi } from "../api/intelligenceClient";
import type {
  BipartitePathResponse,
  ClusterRiskRow,
  NetworkCompareResponse,
  NetworkDossierResponse,
} from "../api/intelligenceTypes";
import { Card, ErrorBanner, LoadingState, NoticeBanner } from "../components/intelUi";
import { fmtInt } from "../utils/format";

export function CoordinatedNetworksPage({
  onInspectAccount,
}: {
  onInspectAccount: (accountId: string) => void;
}) {
  const [minSharedCp, setMinSharedCp] = useState<2 | 3>(3);
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState("cluster_priority_score");
  const [items, setItems] = useState<ClusterRiskRow[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [dossier, setDossier] = useState<NetworkDossierResponse | null>(null);
  const [dossierLoading, setDossierLoading] = useState(false);

  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([]);
  const [comparison, setComparison] = useState<NetworkCompareResponse | null>(null);

  const [pathStart, setPathStart] = useState("ACCT_044172");
  const [pathEnd, setPathEnd] = useState("ACCT_094294");
  const [pathHops, setPathHops] = useState(4);
  const [pathResult, setPathResult] = useState<BipartitePathResponse | null>(null);
  const [pathError, setPathError] = useState<string | null>(null);

  const limit = 15;

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    intelligenceApi
      .networks({ minSharedCp, q: query || undefined, sortBy, sortDir: "desc", limit, offset })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setTotal(res.total);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : "Failed to load networks.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [minSharedCp, query, sortBy, offset]);

  const openDossier = (cid: string) => {
    setDossierLoading(true);
    setError(null);
    intelligenceApi
      .networkDossier(cid, minSharedCp)
      .then(setDossier)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load cluster dossier."))
      .finally(() => setDossierLoading(false));
  };

  const toggleCompare = (cid: string) => {
    setSelectedForCompare((prev) =>
      prev.includes(cid)
        ? prev.filter((x) => x !== cid)
        : prev.length < 5
          ? [...prev, cid]
          : prev,
    );
  };

  const runCompare = () => {
    if (selectedForCompare.length < 2) return;
    setError(null);
    intelligenceApi
      .compareNetworks(selectedForCompare, minSharedCp)
      .then(setComparison)
      .catch((e) => setError(e instanceof Error ? e.message : "Comparison failed."));
  };

  const runPathSearch = () => {
    setPathError(null);
    setPathResult(null);
    intelligenceApi
      .bipartitePath(pathStart.trim(), pathEnd.trim(), pathHops)
      .then(setPathResult)
      .catch((e) => setPathError(e instanceof Error ? e.message : "Path search failed."));
  };

  return (
    <div className="space-y-6">
      <NoticeBanner>
        Candidate clusters represent unsupervised shared-counterparty structure for analyst review
        only — <strong>not</strong> confirmed criminal networks. <code>cv_oof</code> and{" "}
        <code>frozen_baseline_v1</code> member scores are kept strictly separate.
      </NoticeBanner>

      {error && <ErrorBanner message={error} />}

      <Card
        title="Candidate Shared-Counterparty Networks"
        subtitle={`${fmtInt(total)} multi-account component(s) at min_shared_cp ≥ ${minSharedCp}`}
      >
        <div className="mb-4 flex flex-wrap items-center gap-3 text-xs">
          <div className="inline-flex rounded border border-[#E5E3DE] bg-[#F7F6F3] p-0.5">
            {([3, 2] as const).map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => {
                  setMinSharedCp(tier);
                  setOffset(0);
                  setSelectedForCompare([]);
                  setComparison(null);
                  setDossier(null);
                }}
                className={`rounded px-3 py-1 font-medium ${
                  minSharedCp === tier
                    ? "bg-white text-[#1D4E89] shadow-sm"
                    : "text-[#555B66] hover:text-[#181A1F]"
                }`}
              >
                ≥{tier} Shared CP {tier === 3 ? "(High-Precision)" : "(Exploratory)"}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOffset(0);
            }}
            placeholder="Search COMP_00001…"
            className="rounded border border-[#E5E3DE] bg-white px-2.5 py-1.5 text-xs focus:border-[#1D4E89] focus:outline-none"
          />

          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            aria-label="Sort candidate networks"
            className="rounded border border-[#E5E3DE] bg-white px-2.5 py-1.5 text-xs"
          >
            <option value="cluster_priority_score">Sort: Priority Score</option>
            <option value="raw_topology_score">Sort: Raw Topology</option>
            <option value="temporal_sync">Sort: 24h Temporal Sync</option>
            <option value="account_count">Sort: Account Count</option>
            <option value="branch_concentration">Sort: Same-Branch Share</option>
          </select>

          <button
            type="button"
            disabled={selectedForCompare.length < 2}
            onClick={runCompare}
            className="ml-auto rounded border border-[#1D4E89] bg-[#EEF3F9] px-3 py-1.5 font-medium text-[#1D4E89] disabled:opacity-40"
          >
            Compare Selected ({selectedForCompare.length}/5)
          </button>
        </div>

        {loading ? (
          <LoadingState label="Loading candidate networks…" />
        ) : items.length === 0 ? (
          <p className="py-8 text-center text-sm text-[#767D89]">
            No candidate networks match your filters.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#E5E3DE] text-[#555B66]">
                  <th className="py-2 pr-2">Compare</th>
                  <th className="py-2 pr-3">Component</th>
                  <th className="py-2 pr-3 text-right">Accts</th>
                  <th className="py-2 pr-3 text-right">CPs</th>
                  <th className="py-2 pr-3 text-right">Priority</th>
                  <th className="py-2 pr-3 text-right">24h Sync</th>
                  <th className="py-2 pr-3 text-right">Same Branch</th>
                  <th className="py-2 pr-3 text-right">cv_oof Mean (n)</th>
                  <th className="py-2 pr-3 text-right">frozen Mean (n)</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EFECE6]">
                {items.map((row) => (
                  <tr key={row.component_id} className="hover:bg-[#FAF9F6]">
                    <td className="py-2 pr-2">
                      <input
                        type="checkbox"
                        aria-label={`Select ${row.component_id} for comparison`}
                        checked={selectedForCompare.includes(row.component_id)}
                        onChange={() => toggleCompare(row.component_id)}
                      />
                    </td>
                    <td className="mono py-2 pr-3 font-medium text-[#181A1F]">
                      {row.component_id}
                    </td>
                    <td className="mono py-2 pr-3 text-right">{row.account_count}</td>
                    <td className="mono py-2 pr-3 text-right">{row.counterparty_count}</td>
                    <td className="mono py-2 pr-3 text-right font-semibold text-[#1D4E89]">
                      {row.cluster_priority_score.toFixed(4)}
                    </td>
                    <td className="mono py-2 pr-3 text-right">
                      {(row.temporal_sync * 100).toFixed(1)}%
                    </td>
                    <td className="mono py-2 pr-3 text-right">
                      {(row.branch_concentration * 100).toFixed(1)}%
                    </td>
                    <td className="mono py-2 pr-3 text-right">
                      {row.oof_member_cnt > 0 && row.oof_mean_score != null
                        ? `${row.oof_mean_score.toFixed(3)} (${row.oof_member_cnt})`
                        : "—"}
                    </td>
                    <td className="mono py-2 pr-3 text-right">
                      {row.frozen_member_cnt > 0 && row.frozen_mean_score != null
                        ? `${row.frozen_mean_score.toFixed(3)} (${row.frozen_member_cnt})`
                        : "—"}
                    </td>
                    <td className="py-2">
                      <button
                        type="button"
                        onClick={() => openDossier(row.component_id)}
                        className="rounded border border-[#E5E3DE] bg-white px-2.5 py-1 text-[11px] font-medium text-[#1D4E89] hover:bg-[#EEF3F9]"
                      >
                        Dossier
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="mt-4 flex items-center justify-between text-xs text-[#555B66]">
          <span>
            Showing {total === 0 ? 0 : offset + 1}–{Math.min(offset + limit, total)} of {total}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - limit))}
              className="rounded border border-[#E5E3DE] px-2.5 py-1 disabled:opacity-40"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={offset + limit >= total}
              onClick={() => setOffset((o) => o + limit)}
              className="rounded border border-[#E5E3DE] px-2.5 py-1 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </Card>

      {comparison && (
        <Card
          title="Side-by-Side Network Comparison"
          subtitle={`Comparing ${comparison.found_count} candidate cluster(s)`}
        >
          {comparison.mixed_score_population_warning && (
            <div className="mb-3">
              <NoticeBanner>{comparison.mixed_score_population_warning}</NoticeBanner>
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#E5E3DE] text-[#555B66]">
                  <th className="py-2 pr-3">Metric</th>
                  {comparison.clusters.map((c) => (
                    <th key={c.component_id} className="mono py-2 pr-3">
                      {c.component_id}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EFECE6]">
                {[
                  ["Accounts", (c: ClusterRiskRow) => String(c.account_count)],
                  ["Shared Counterparties", (c: ClusterRiskRow) => String(c.counterparty_count)],
                  ["Backbone Edges", (c: ClusterRiskRow) => String(c.edge_count)],
                  ["Priority Score", (c: ClusterRiskRow) => c.cluster_priority_score.toFixed(4)],
                  ["Raw Topology", (c: ClusterRiskRow) => c.raw_topology_score.toFixed(4)],
                  ["Size Shrinkage", (c: ClusterRiskRow) => c.size_shrinkage.toFixed(4)],
                  ["24h Temporal Sync", (c: ClusterRiskRow) => `${(c.temporal_sync * 100).toFixed(1)}%`],
                  ["Split Coverage", (c: ClusterRiskRow) => c.split_coverage],
                  [
                    "cv_oof Mean (n)",
                    (c: ClusterRiskRow) =>
                      c.oof_mean_score != null
                        ? `${c.oof_mean_score.toFixed(3)} (${c.oof_member_cnt})`
                        : "—",
                  ],
                  [
                    "frozen Mean (n)",
                    (c: ClusterRiskRow) =>
                      c.frozen_mean_score != null
                        ? `${c.frozen_mean_score.toFixed(3)} (${c.frozen_member_cnt})`
                        : "—",
                  ],
                ].map(([label, fn]) => (
                  <tr key={label as string}>
                    <td className="py-1.5 pr-3 font-medium text-[#555B66]">{label as string}</td>
                    {comparison.clusters.map((c) => (
                      <td key={c.component_id} className="mono py-1.5 pr-3">
                        {(fn as (x: ClusterRiskRow) => string)(c)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {dossierLoading && <LoadingState label="Loading cluster investigation dossier…" />}
      {dossier && !dossierLoading && (
        <Card
          title={`Network Dossier · ${dossier.component_id}`}
          subtitle={`min_shared_cp ≥ ${dossier.min_shared_cp} · ${dossier.cluster.account_count} accounts · ${dossier.cluster.counterparty_count} shared counterparties`}
        >
          <div className="mb-4 flex flex-wrap gap-2 text-xs">
            {(["md", "json", "csv"] as const).map((fmt) => (
              <a
                key={fmt}
                href={intelligenceApi.networkExportUrl(
                  dossier.component_id,
                  dossier.min_shared_cp as 2 | 3,
                  fmt,
                )}
                className="rounded border border-[#E5E3DE] bg-[#F7F6F3] px-3 py-1.5 font-medium text-[#1D4E89] hover:bg-[#EEF3F9]"
              >
                Export {fmt.toUpperCase()}
              </a>
            ))}
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#555B66]">
                Connected Accounts ({dossier.members.length})
              </h3>
              <div className="max-h-64 overflow-y-auto rounded border border-[#E5E3DE]">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#F7F6F3] text-[#555B66]">
                    <tr>
                      <th className="px-2 py-1.5">Account</th>
                      <th className="px-2 py-1.5">Source</th>
                      <th className="px-2 py-1.5 text-right">Score</th>
                      <th className="px-2 py-1.5 text-right">Txns</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFECE6]">
                    {dossier.members.map((m) => (
                      <tr key={m.account_id}>
                        <td className="px-2 py-1.5">
                          <button
                            type="button"
                            onClick={() => onInspectAccount(m.account_id)}
                            className="mono font-medium text-[#1D4E89] hover:underline"
                          >
                            {m.account_id}
                          </button>
                        </td>
                        <td className="mono px-2 py-1.5 text-[11px] text-[#555B66]">
                          {m.prediction_source ?? "—"}
                        </td>
                        <td className="mono px-2 py-1.5 text-right">
                          {m.model_score != null ? m.model_score.toFixed(3) : "—"}
                        </td>
                        <td className="mono px-2 py-1.5 text-right">
                          {m.total_tx_cnt ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#555B66]">
                Evidence Summary (explain_v2)
              </h3>
              <div className="space-y-2">
                {dossier.evidence.items.map((ev) => (
                  <div
                    key={ev.evidence_id}
                    className="rounded border border-[#E5E3DE] bg-[#FAF9F6] p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[#181A1F]">{ev.title}</span>
                      <span className="rounded bg-[#EEF3F9] px-1.5 py-0.5 text-[10px] font-medium text-[#1D4E89]">
                        {ev.evidence_type}
                      </span>
                    </div>
                    <p className="mt-1 text-[#555B66]">{ev.description}</p>
                    <p className="mono mt-1 text-[10px] text-[#767D89]">{ev.evidence_id}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {dossier.shared_counterparties.length > 0 && (
            <div className="mt-4">
              <p className="mb-1 text-xs font-semibold uppercase tracking-wider text-[#555B66]">
                Shared Counterparties (CP_* distinct from ACCT_*)
              </p>
              <div className="flex flex-wrap gap-1.5">
                {dossier.shared_counterparties.slice(0, 30).map((cp) => (
                  <span
                    key={cp}
                    className="mono rounded border border-[#E5E3DE] bg-white px-2 py-0.5 text-[11px] text-[#555B66]"
                  >
                    {cp}
                  </span>
                ))}
              </div>
            </div>
          )}
        </Card>
      )}

      <Card
        title="Bounded Bipartite Path Finder"
        subtitle="Shortest paths strictly on ACCOUNT ↔ COUNTERPARTY (max 4 hops)"
      >
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={pathStart}
            onChange={(e) => setPathStart(e.target.value)}
            placeholder="Start ACCT_* or CP_*"
            className="mono rounded border border-[#E5E3DE] px-2.5 py-1.5"
          />
          <input
            type="text"
            value={pathEnd}
            onChange={(e) => setPathEnd(e.target.value)}
            placeholder="End ACCT_* or CP_*"
            className="mono rounded border border-[#E5E3DE] px-2.5 py-1.5"
          />
          <select
            value={pathHops}
            onChange={(e) => setPathHops(Number(e.target.value))}
            aria-label="Maximum hops"
            className="rounded border border-[#E5E3DE] px-2 py-1.5"
          >
            <option value={2}>Max 2 hops</option>
            <option value={3}>Max 3 hops</option>
            <option value={4}>Max 4 hops</option>
          </select>
          <button
            type="button"
            onClick={runPathSearch}
            className="rounded border border-[#1D4E89] bg-[#1D4E89] px-3 py-1.5 font-medium text-white hover:bg-[#163D6B]"
          >
            Find Path
          </button>
        </div>
        {pathError && <div className="mt-3"><ErrorBanner message={pathError} /></div>}
        {pathResult && (
          <div className="mt-3 space-y-2 text-xs">
            <p className="text-[#555B66]">
              Shortest hops: <strong>{pathResult.shortest_hops ?? "None within cap"}</strong> ·
              Expanded {pathResult.nodes_expanded} nodes / {pathResult.edges_traversed} edges
              {pathResult.truncated ? " (truncated by safety cap)" : ""}
            </p>
            {pathResult.paths.map((p, idx) => (
              <div
                key={idx}
                className="mono overflow-x-auto rounded border border-[#E5E3DE] bg-[#F7F6F3] px-3 py-2 text-[11px]"
              >
                {p.map((node) => `${node.id} (${node.node_type})`).join(" → ")}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
