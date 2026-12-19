import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { intelligenceApi } from "../api/intelligenceClient";
import type { EvaluationCurvesResponse } from "../api/intelligenceTypes";
import { ChartFrame } from "./ChartFrame";
import { GlossaryTip } from "./GlossaryTip";
import { LoadingBlock, MetricCard } from "./ui";

/**
 * Displays ACTUAL downsampled ROC and Precision-Recall curves computed directly
 * from real `cv_oof` training predictions joined server-side to `train_labels.csv`.
 * Never reconstructs curves from aggregate metrics or exposes individual labels.
 */
export function EvaluationCurvesPanel() {
  const [data, setData] = useState<EvaluationCurvesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    intelligenceApi
      .evaluationCurves()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : "Failed to load evaluation curves.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <LoadingBlock label="Computing exact cv_oof ROC & PR curves…" />;
  if (error) {
    return (
      <div className="rounded-lg border border-[#FECDD3] bg-[#FFF1F2] p-3 text-xs text-[#BE123C]">
        {error}
      </div>
    );
  }
  if (!data || !data.available) {
    return (
      <div className="rounded-lg border border-dashed border-[#D5DBE4] bg-white p-6 text-center text-xs text-[#697386]">
        {data?.reason ?? "Exact ROC/PR curve data unavailable."}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <MetricCard
          label="ROC-AUC (cv_oof)"
          value={data.roc_auc?.toFixed(4) ?? "—"}
          badge="Exact"
          sublabel={`${data.n_accounts?.toLocaleString("en-IN")} train accts`}
        />
        <MetricCard
          label="PR-AUC (cv_oof)"
          value={data.pr_auc?.toFixed(4) ?? "—"}
          badge="Exact"
          sublabel={`Base rate ${((data.base_rate ?? 0) * 100).toFixed(2)}%`}
        />
        <MetricCard
          label="Recall @ Top 1%"
          value={`${((data.recall_at_1pct ?? 0) * 100).toFixed(1)}%`}
          sublabel={`Precision ${((data.precision_at_1pct ?? 0) * 100).toFixed(1)}%`}
        />
        <MetricCard
          label="Recall @ Top 5%"
          value={`${((data.recall_at_5pct ?? 0) * 100).toFixed(1)}%`}
          sublabel={`Precision ${((data.precision_at_5pct ?? 0) * 100).toFixed(1)}%`}
        />
        <MetricCard
          label="Brier (Uncalibrated)"
          value={data.brier_score_uncalibrated?.toFixed(5) ?? "—"}
          badge="Raw"
          sublabel="Lower = closer to 0/1 labels"
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <ChartFrame
          title="ROC Curve (Exact cv_oof Points)"
          subtitle="True positive rate vs false positive rate across all thresholds"
          height={240}
          footer={
            <span>
              Diagonal dashed line = random ranking. <GlossaryTip id="roc-auc" />
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.roc_points} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis
                dataKey="fpr"
                type="number"
                domain={[0, 1]}
                tick={{ fontSize: 10, fill: "#697386" }}
                label={{ value: "False Positive Rate", position: "insideBottom", offset: -4, fontSize: 10, fill: "#697386" }}
              />
              <YAxis
                type="number"
                domain={[0, 1]}
                tick={{ fontSize: 10, fill: "#697386" }}
                label={{ value: "TPR", angle: -90, position: "insideLeft", fontSize: 10, fill: "#697386" }}
              />
              <ReferenceLine
                segment={[
                  { x: 0, y: 0 },
                  { x: 1, y: 1 },
                ]}
                stroke="#94A3B8"
                strokeDasharray="4 4"
              />
              <Tooltip
                formatter={(v: number) => v.toFixed(4)}
                labelFormatter={(fpr) => `FPR: ${Number(fpr).toFixed(4)}`}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 11, borderRadius: 6 }}
              />
              <Line type="monotone" dataKey="tpr" stroke="#315EFB" strokeWidth={2.2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartFrame>

        <ChartFrame
          title="Precision-Recall Curve (Exact cv_oof Points)"
          subtitle="Precision vs recall trade-off under rare (~1.1%) mule prevalence"
          height={240}
          footer={
            <span>
              Dashed line = base prevalence ({((data.base_rate ?? 0) * 100).toFixed(2)}%).{" "}
              <GlossaryTip id="pr-auc" />
            </span>
          }
        >
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.pr_points} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EBF0" />
              <XAxis
                dataKey="recall"
                type="number"
                domain={[0, 1]}
                tick={{ fontSize: 10, fill: "#697386" }}
                label={{ value: "Recall", position: "insideBottom", offset: -4, fontSize: 10, fill: "#697386" }}
              />
              <YAxis
                type="number"
                domain={[0, 1]}
                tick={{ fontSize: 10, fill: "#697386" }}
                label={{ value: "Precision", angle: -90, position: "insideLeft", fontSize: 10, fill: "#697386" }}
              />
              <ReferenceLine y={data.base_rate ?? 0.011} stroke="#94A3B8" strokeDasharray="4 4" />
              <Tooltip
                formatter={(v: number) => v.toFixed(4)}
                labelFormatter={(rec) => `Recall: ${Number(rec).toFixed(4)}`}
                contentStyle={{ borderColor: "#E8EBF0", fontSize: 11, borderRadius: 6 }}
              />
              <Line
                type="monotone"
                dataKey="precision"
                stroke="#4338CA"
                strokeWidth={2.2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </ChartFrame>
      </div>
      <p className="text-[11px] text-[#8792A2]">{data.note}</p>
    </div>
  );
}
