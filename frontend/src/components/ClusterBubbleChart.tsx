import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { ClusterRiskRow } from "../api/intelligenceTypes";
import { ChartFrame } from "./ChartFrame";
import { toFinite } from "../utils/chartData";

/**
 * Interactive Bubble / Scatter visualization comparing candidate clusters by
 * account count (X), unsupervised priority score (Y), and shared counterparty
 * count (bubble size), strictly grouped by `split_coverage` so unlabelled test
 * accounts are never presented as confirmed mules.
 */
export function ClusterBubbleChart({
  clusters,
  onSelectCluster,
}: {
  clusters: ClusterRiskRow[];
  onSelectCluster?: (componentId: string) => void;
}) {
  const oofOnly = clusters
    .filter((c) => c.split_coverage === "cv_oof_only")
    .map((c) => ({ ...c, x: toFinite(c.account_count), y: toFinite(c.cluster_priority_score), z: Math.max(1, toFinite(c.counterparty_count)) }));
  const mixed = clusters
    .filter((c) => c.split_coverage === "mixed_reported_separately")
    .map((c) => ({ ...c, x: toFinite(c.account_count), y: toFinite(c.cluster_priority_score), z: Math.max(1, toFinite(c.counterparty_count)) }));
  const frozenOnly = clusters
    .filter((c) => c.split_coverage === "frozen_baseline_v1_only")
    .map((c) => ({ ...c, x: toFinite(c.account_count), y: toFinite(c.cluster_priority_score), z: Math.max(1, toFinite(c.counterparty_count)) }));

  return (
    <ChartFrame
      title="Candidate Cluster Priority vs Size (Bubble Chart)"
      subtitle="Bubble size = shared counterparties (CP_*). Click any cluster bubble to open its dossier."
      height={260}
      isEmpty={clusters.length === 0}
      emptyText="No candidate clusters in current view."
      footer="Grouped strictly by score-population coverage — unlabelled test accounts are NOT confirmed mules."
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 10, right: 16, bottom: 8, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
          <XAxis
            type="number"
            dataKey="x"
            name="Accounts"
            tick={{ fontSize: 11, fill: "#697386" }}
            label={{ value: "Accounts", position: "insideBottom", offset: -4, fontSize: 10, fill: "#697386" }}
          />
          <YAxis
            type="number"
            dataKey="y"
            name="Priority"
            domain={[0, 1]}
            tick={{ fontSize: 11, fill: "#697386" }}
            tickFormatter={(v: number) => v.toFixed(2)}
          />
          <ZAxis type="number" dataKey="z" range={[60, 460]} name="Shared CPs" />
          <Tooltip
            cursor={{ strokeDasharray: "3 3" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as ClusterRiskRow;
              return (
                <div className="rounded-md border border-[#E8EBF0] bg-white p-2.5 text-[11px] shadow-md">
                  <p className="mono font-semibold text-[#171923]">{d.component_id}</p>
                  <p className="text-[#697386]">
                    {d.account_count} accts · {d.counterparty_count} shared CPs · priority{" "}
                    <span className="mono font-semibold text-[#315EFB]">
                      {d.cluster_priority_score.toFixed(3)}
                    </span>
                  </p>
                  <p className="mt-0.5 text-[10px] text-[#8792A2]">
                    Coverage: {d.split_coverage} · 24h sync {(d.temporal_sync * 100).toFixed(1)}%
                  </p>
                </div>
              );
            }}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {oofOnly.length > 0 && (
            <Scatter
              name="cv_oof only"
              data={oofOnly}
              fill="#4338CA"
              fillOpacity={0.78}
              onClick={(pt) => onSelectCluster?.(String((pt as unknown as ClusterRiskRow).component_id))}
              className="cursor-pointer"
            />
          )}
          {mixed.length > 0 && (
            <Scatter
              name="Mixed (reported separately)"
              data={mixed}
              fill="#315EFB"
              fillOpacity={0.78}
              onClick={(pt) => onSelectCluster?.(String((pt as unknown as ClusterRiskRow).component_id))}
              className="cursor-pointer"
            />
          )}
          {frozenOnly.length > 0 && (
            <Scatter
              name="frozen_baseline_v1 only"
              data={frozenOnly}
              fill="#64748B"
              fillOpacity={0.78}
              onClick={(pt) => onSelectCluster?.(String((pt as unknown as ClusterRiskRow).component_id))}
              className="cursor-pointer"
            />
          )}
        </ScatterChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
