export type EvidenceType =
  | "OBSERVED_FACT"
  | "COMPUTED_INDICATOR"
  | "MODEL_OUTPUT"
  | "ANALYTICAL_INTERPRETATION"
  | "DATA_QUALITY_WARNING";

export interface IntelligenceOverview {
  generated_at: string;
  intelligence_ready: boolean;
  artifacts_available: Record<string, boolean>;
  active_run: {
    run_id: string;
    model_id: string;
    model_version: string;
    feature_version: string;
    completed_at: string | null;
    total_accounts: number;
    train_oof_count: number;
    test_scored_count: number;
    score_display_label: string;
  } | null;
  accounts_summary: {
    total_analysed: number;
    active_accounts: number;
    zero_tx_accounts: number;
    min_timestamp: string | null;
    max_timestamp: string | null;
  } | null;
  flow_summary: {
    accounts_with_1h_passthrough: number;
    accounts_with_high_passthrough_70pct: number;
    total_gross_inflow_inr: number;
    total_gross_outflow_inr: number;
    total_reversal_rows: number;
    median_pass_through_ratio_active: number;
    p90_pass_through_ratio_active: number;
    median_holding_time_min: number;
  } | null;
  pattern_summary: {
    accounts_with_90d_reactivation: number;
    accounts_with_45k_50k_tx: number;
    accounts_with_high_45k_50k_share: number;
    accounts_with_same_day_split_proxy: number;
    accounts_with_high_first_30d_share: number;
  } | null;
  peer_anomaly_histogram: { bucket: string; count: number }[];
  pass_through_histogram: { bucket: string; count: number }[];
  networks_summary: Record<
    string,
    {
      candidate_clusters: number;
      accounts_in_clusters: number;
      max_priority_score: number;
      median_priority_score: number;
      high_priority_ge_0_35: number;
      clusters_with_24h_coactivity: number;
    }
  >;
  validation_freshness?: {
    runtime_sec: number | null;
    peak_rss_mb: number | null;
    cutoff_causality_ok: boolean | null;
    evidence_reproducible: boolean | null;
    min3_perm_p_value: number | null;
    min3_louvain_ari: number | null;
  } | null;
  limitations: string[];
}

export interface ClusterRiskRow {
  component_id: string;
  account_count: number;
  counterparty_count: number;
  edge_count: number;
  density: number;
  mean_shared_cp_cnt: number;
  max_shared_cp_cnt: number;
  shared_cp_strength: number;
  coactive_edge_share_24h: number;
  coactive_edge_share_1h: number;
  coactive_edge_share_7d: number;
  temporal_sync: number;
  same_branch_edge_share: number;
  branch_concentration: number;
  raw_topology_score: number;
  size_shrinkage: number;
  cluster_priority_score: number;
  oof_member_cnt: number;
  oof_mean_score: number | null;
  oof_max_score: number | null;
  frozen_member_cnt: number;
  frozen_mean_score: number | null;
  frozen_max_score: number | null;
  split_coverage: string;
  score_disclaimer?: string;
}

export interface NetworkListResponse {
  min_shared_cp: number;
  items: ClusterRiskRow[];
  total: number;
  limit: number;
  offset: number;
  available: boolean;
  disclaimer?: string;
  note?: string;
}

export interface EvidenceItemV2 {
  evidence_id: string;
  subject_id: string;
  evidence_type: EvidenceType;
  title: string;
  description: string;
  source_tx_ids: string[];
  time_range: string | null;
  method: string;
  metric_value: unknown;
  data_source: string;
  limitation: string;
  reproducibility: Record<string, unknown>;
}

export interface ExplanationV2 {
  schema_version: string;
  evidence_count: number;
  evidence_by_type: Record<EvidenceType, number>;
  items: EvidenceItemV2[];
}

export interface NetworkMemberRow {
  account_id: string;
  total_tx_cnt: number | null;
  distinct_cp_cnt: number | null;
  gross_inflow_amt: number | null;
  gross_outflow_amt: number | null;
  pass_through_ratio_window: number | null;
  model_score: number | null;
  prediction_source: string | null;
  split_role: string | null;
}

export interface NetworkDossierResponse {
  component_id: string;
  min_shared_cp: number;
  cluster: ClusterRiskRow;
  members: NetworkMemberRow[];
  edges: {
    account_a: string;
    account_b: string;
    shared_cp_cnt: number;
    jaccard: number;
    adamic_adar: number;
    same_branch?: boolean;
  }[];
  shared_counterparties: string[];
  evidence: ExplanationV2;
  limitations: string[];
}

export interface NetworkCompareResponse {
  min_shared_cp: number;
  requested_ids: string[];
  found_count: number;
  clusters: ClusterRiskRow[];
  split_coverage_values: string[];
  mixed_score_population_warning: string | null;
  limitations: string[];
}

export interface OcclusionGroup {
  group: string;
  label: string;
  n_features_perturbed: number;
  occluded_score: number;
  score_delta: number;
  direction: "upward" | "downward" | "neutral";
}

export interface FlowProximityEvent {
  account_id: string;
  currency: string;
  debit_tx_id: string;
  debit_ts: string;
  debit_amount: number;
  debit_counterparty_id: string;
  credit_tx_id: string;
  credit_ts: string;
  credit_amount: number;
  credit_counterparty_id: string;
  holding_time_min: number;
  matched_proxy_amt: number;
  method: string;
  disclaimer: string;
}

export interface AccountIntelligenceResponse {
  account_id: string;
  model_output: {
    model_id: string | null;
    model_score: number | null;
    prediction_source: string | null;
    split_role: string | null;
    score_display_label: string;
    calibration_status: string;
  };
  flow_features: Record<string, unknown> | null;
  pattern_features: Record<string, unknown> | null;
  peer_deviations: Record<string, unknown> | null;
  network_memberships: {
    min_shared_cp_3: string | null;
    min_shared_cp_2: string | null;
  };
  occlusion_attribution: {
    model_id: string;
    base_score: number;
    score_label: string;
    method: string;
    groups: OcclusionGroup[];
    disclaimer: string;
  } | null;
  traceable_flow_events: FlowProximityEvent[];
  explanation_v2: ExplanationV2;
}

export interface AccountFlowResponse {
  account_id: string;
  match_window_hours: number;
  flow_summary: Record<string, unknown> | null;
  monthly_cashflow: {
    month: string;
    inflow_amt: number;
    outflow_amt: number;
    tx_cnt: number;
    reversal_cnt: number;
  }[];
  top_inflow_counterparties: { counterparty_id: string; tx_cnt: number; total_amt: number }[];
  top_outflow_counterparties: { counterparty_id: string; tx_cnt: number; total_amt: number }[];
  proximity_pairs: FlowProximityEvent[];
  disclaimer: string;
}

export interface TimelineEvent {
  timestamp: string;
  category: string;
  evidence_type: EvidenceType;
  title: string;
  detail: string;
  source_tx_ids: string[];
  provenance: string;
}

export interface AccountTimelineResponse {
  account_id: string;
  total_events: number;
  events: TimelineEvent[];
}

export interface BipartitePathResponse {
  start: { id: string; node_type: string };
  end: { id: string; node_type: string };
  max_hops: number;
  paths: { id: string; node_type: string }[][];
  shortest_hops: number | null;
  nodes_expanded: number;
  edges_traversed: number;
  truncated: boolean;
}

export interface HeatmapCell {
  dow: number;
  hour: number;
  tx_cnt: number;
  total_amt: number;
}

export interface AccountHeatmapResponse {
  account_id: string;
  total_transactions: number;
  max_cell_tx: number;
  cells: HeatmapCell[];
  note: string;
}

export interface EvaluationCurvesResponse {
  available: boolean;
  reason?: string;
  model_id?: string;
  run_id?: string;
  evaluation_scope?: string;
  n_accounts?: number;
  n_positives?: number;
  base_rate?: number;
  roc_auc?: number;
  pr_auc?: number;
  brier_score_uncalibrated?: number;
  recall_at_1pct?: number;
  recall_at_5pct?: number;
  precision_at_1pct?: number;
  precision_at_5pct?: number;
  roc_points: { fpr: number; tpr: number; threshold: number }[];
  pr_points: { recall: number; precision: number }[];
  note?: string;
}

export interface BenchmarkMetricStat {
  mean: number;
  std: number;
}

export interface ModelComparisonRow {
  model_key: string;
  display_name: string;
  role: string;
  roc_auc?: BenchmarkMetricStat | null;
  pr_auc?: BenchmarkMetricStat | null;
  f1?: BenchmarkMetricStat | null;
  precision_at_1pct?: BenchmarkMetricStat | null;
  recall_at_1pct?: BenchmarkMetricStat | null;
  precision_at_5pct?: BenchmarkMetricStat | null;
  recall_at_5pct?: BenchmarkMetricStat | null;
  pooled_oof_roc_auc?: number | null;
  pooled_oof_pr_auc?: number | null;
  pooled_top_240?: SimilarityBudgetStats | null;
  roc_auc_ci95?: { low: number; high: number } | null;
  pr_auc_ci95?: { low: number; high: number } | null;
}

export interface FixedBudgetStrategyRow {
  strategy: string;
  ml_slots: number;
  graph_slots: number;
  accounts_reviewed: number;
  mules_captured: number;
  precision: number;
  recall_of_263: number;
  lift: number;
  unique_additional_accounts: number;
  additional_mules_found: number;
  accounts_displaced_from_ml_queue: number;
  ml_mules_displaced: number;
  net_mule_delta_vs_ml_240: number;
}

export interface FixedBudgetGraphExperiment {
  eligible_population: number;
  total_labelled_mules: number;
  base_rate: number;
  budget: number;
  ml_source: string;
  graph_source: string;
  strategies: FixedBudgetStrategyRow[];
}

export interface ReviewCapacityAnalysis {
  eligible_population: number;
  total_labelled_mules: number;
  base_rate: number;
  capacities: number[];
  by_model: Record<string, SimilarityBudgetStats[]>;
}

export interface MlGraphOverlapSummary {
  eligible_population: number;
  total_labelled_mules: number;
  base_rate: number;
  ml_model: string;
  graph_method: string;
  ml_top_240_accounts: number;
  graph_top_240_accounts: number;
  accounts_in_both: number;
  combined_unique_accounts_reviewed: number;
  mules_by_ml: number;
  mules_by_graph: number;
  mules_by_both: number;
  mules_only_by_ml: number;
  mules_only_by_graph: number;
  combined_unique_mules: number;
  ml_metrics: { precision: number; recall_of_263: number; lift: number };
  graph_metrics: { precision: number; recall_of_263: number; lift: number };
  combined_metrics: {
    precision: number;
    recall_of_263: number;
    lift: number;
    unique_incremental_mules_from_graph: number;
    unique_incremental_recall_pp: number;
  };
}

export interface SimilarityBudgetStats {
  budget: number;
  train_accounts_reviewed: number;
  mules_identified: number;
  precision: number;
  recall_of_263: number;
  lift: number;
}

export interface BenchmarksSummaryResponse {
  operating_mode: string;
  available: boolean;
  protocol?: {
    cv: string;
    group_col: string;
    n_splits: number;
    train_accounts: number;
    train_positives: number;
  } | null;
  model_comparison: ModelComparisonRow[];
  counterparty_similarity?: {
    train_accounts: number;
    train_positives: number;
    tiers: Record<
      string,
      {
        total_edges: number;
        total_components: number;
        metrics: Record<
          string,
          {
            top_20_clusters: SimilarityBudgetStats;
            top_100_accounts: SimilarityBudgetStats;
            top_240_accounts: SimilarityBudgetStats;
          }
        >;
      }
    >;
    ml_vs_graph_overlap?: MlGraphOverlapSummary | null;
    fixed_budget_graph_experiment?: FixedBudgetGraphExperiment | null;
    review_capacity_analysis?: ReviewCapacityAnalysis | null;
  } | null;
  scientific_validity_disclosures: { topic: string; finding: string }[];
}

export interface CaseHistoryEvent {
  event_id: number;
  account_id: string;
  event_type: string;
  actor: string;
  summary: string;
  detail: string | null;
  created_at: string;
}

export interface CaseHistoryResponse {
  account_id: string;
  label: string;
  total: number;
  events: CaseHistoryEvent[];
}
