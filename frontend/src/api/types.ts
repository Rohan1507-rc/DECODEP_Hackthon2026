export type PageId =
  | "walkthrough"
  | "overview"
  | "intelligence"
  | "detection"
  | "accounts"
  | "investigation"
  | "flow-evidence"
  | "network"
  | "coordinated-networks"
  | "reports"
  | "datasets";

export type CaseStatus = "open" | "under_review" | "escalated" | "insufficient_evidence" | "cleared";
export type PredictionSource = "cv_oof" | "frozen_baseline_v1";

export interface DatasetMetadata {
  dataset_id: string;
  display_name: string;
  source_alias: string;
  currency: string;
  transaction_count: number;
  account_count: number;
  active_account_count: number;
  zero_tx_account_count: number;
  counterparty_count: number;
  train_account_count: number;
  test_account_count: number;
  min_timestamp: string | null;
  max_timestamp: string | null;
  sha256_transactions: string | null;
  sha256_features: string | null;
  validation_status: string;
  processing_status: string;
  updated_at: string;
}

export interface DatasetValidationResponse {
  dataset_id: string;
  validation_status: "verified" | "warning" | "failed";
  checks: Record<string, number>;
  checked_at: string;
}

export interface ModelSummary {
  model_id: string;
  model_version: string;
  display_name: string;
  algorithm: string;
  feature_version: string;
  feature_list_sha256: string;
  n_numeric_features: number;
  n_categorical_features: number;
  n_total_features: number;
  is_default: boolean;
  score_display_label: string;
  calibration_status: string;
  calibration_warning: string;
  artifact_present: boolean;
  train_account_count: number;
  train_positive_count: number;
  trained_at: string;
  cv_roc_auc_mean: number | null;
  cv_roc_auc_std: number | null;
  cv_pr_auc_mean: number | null;
  cv_pr_auc_std: number | null;
  cv_f1_mean: number | null;
  notes: string | null;
}

export interface RunRecord {
  run_id: string;
  dataset_id: string;
  model_id: string;
  model_version: string;
  feature_version: string;
  dataset_sha256: string;
  status: "queued" | "running" | "completed" | "failed";
  progress_pct: number;
  total_accounts: number;
  train_oof_count: number;
  test_scored_count: number;
  zero_tx_count: number;
  error_message: string | null;
  started_at: string;
  completed_at: string | null;
  score_display_label: string;
  snapshot_available: boolean;
}

export interface ScoreBin {
  bucket: string;
  low: number;
  high: number;
  count: number;
}

export interface ActivityBucket {
  tier: string;
  accounts: number;
}

export interface YearlyVolume {
  year: string;
  tx_count: number;
}

export interface OverviewResponse {
  dataset: DatasetMetadata;
  models_available: number;
  latest_run: RunRecord | null;
  recent_runs: RunRecord[];
  score_histogram_frozen: ScoreBin[];
  score_histogram_oof: ScoreBin[];
  activity_buckets: ActivityBucket[];
  yearly_tx_volume: YearlyVolume[];
  score_display_label: string;
  disclaimer: string;
}

export interface AccountListItem {
  account_id: string;
  model_score: number | null;
  score_display_label: string;
  prediction_source: PredictionSource | null;
  split_role: "TRAINING / EVALUATION REFERENCE" | "UNLABELLED TEST ACCOUNT";
  rank: number | null;
  has_tx: boolean;
  tx_cnt: number;
  distinct_cp_cnt: number;
  gross_credit_inr: number;
  gross_debit_inr: number;
  reversal_cnt: number;
  shared_cp_cnt: number;
  two_hop_peer_acct_cnt: number;
  case_status: CaseStatus;
  audit_is_mule?: number | null;
  audit_warning?: string | null;
}

export interface AccountListResponse {
  run_id: string | null;
  model_id: string | null;
  prediction_source_filter: string;
  score_display_label: string;
  total: number;
  limit: number;
  offset: number;
  items: AccountListItem[];
}

export interface FeatureEvidenceItem {
  feature: string;
  label: string;
  group: string;
  value: number | string | null;
  population_median: number | null;
  population_p90: number | null;
  unit: string;
  fact_type: "measured";
}

export interface EvidenceStatement {
  title: string;
  detail: string;
  fact_type: "measured" | "interpretation";
  severity: "high" | "elevated" | "info";
}

export interface MonthlyActivityPoint {
  month: string;
  tx_count: number;
  gross_credit_inr: number;
  gross_debit_inr: number;
  reversal_count: number;
}

export interface CounterpartySummaryItem {
  counterparty_id: string;
  txn_count: number;
  credit_count: number;
  debit_count: number;
  gross_credit_inr: number;
  gross_debit_inr: number;
  reversal_count: number;
  shared_account_count: number;
  direction: "credit" | "debit" | "bidirectional";
}

export interface CaseRecord {
  account_id: string;
  status: CaseStatus;
  analyst_tag: string | null;
  updated_at: string | null;
}

export interface NoteItem {
  note_id: number;
  account_id: string;
  author: string;
  body: string;
  created_at: string;
}

export interface StructuredEvidenceItem {
  title: string;
  detail: string;
  metric_label: string;
  metric_value: string;
  comparison_context: string;
  relevance: string;
  fact_type: "measured" | "interpretation";
}

export interface StructuredEvidenceSummary {
  positive_risk_evidence: StructuredEvidenceItem[];
  counter_evidence: StructuredEvidenceItem[];
  missing_or_insufficient_evidence: StructuredEvidenceItem[];
  note: string;
}

export interface AccountDossierResponse {
  account_id: string;
  customer_id: string | null;
  currency: string;
  run_id: string | null;
  model_id: string | null;
  model_version: string | null;
  feature_version: string | null;
  dataset_fingerprint: string | null;
  model_score: number | null;
  score_display_label: string;
  prediction_source: PredictionSource | null;
  prediction_timestamp: string | null;
  split_role: "TRAINING / EVALUATION REFERENCE" | "UNLABELLED TEST ACCOUNT";
  has_tx: boolean;
  summary: Record<string, number | string | null>;
  customer_context: Record<string, number | string | null>;
  feature_comparisons: FeatureEvidenceItem[];
  evidence: EvidenceStatement[];
  evidence_summary?: StructuredEvidenceSummary | null;
  monthly_activity: MonthlyActivityPoint[];
  top_counterparties: CounterpartySummaryItem[];
  case: CaseRecord;
  notes: NoteItem[];
  limitations: string[];
  audit_is_mule?: number | null;
  audit_warning?: string | null;
}

export interface TransactionItem {
  transaction_id: string;
  transaction_timestamp: string;
  txn_type: string;
  amount: number;
  signed_amount: number;
  is_reversal: boolean;
  currency: string;
  channel: string;
  mcc_code: number;
  counterparty_id: string;
}

export interface TransactionListResponse {
  account_id: string;
  currency: string;
  total: number;
  limit: number;
  offset: number;
  items: TransactionListItem[];
}

export type TransactionListItem = TransactionItem;

export interface NetworkNode {
  id: string;
  node_type: "account" | "counterparty";
  is_seed: boolean;
  label: string;
  degree_in_view: number;
  model_score: number | null;
  prediction_source: PredictionSource | null;
}

export interface NetworkEdge {
  id: string;
  source: string;
  target: string;
  account_id: string;
  counterparty_id: string;
  txn_count: number;
  credit_count: number;
  debit_count: number;
  gross_credit_inr: number;
  gross_debit_inr: number;
  net_signed_inr: number;
  reversal_count: number;
  direction: "credit" | "debit" | "bidirectional";
  currency: string;
  first_ts: string | null;
  last_ts: string | null;
}

export interface NetworkSubgraphResponse {
  seeds: string[];
  hops: number;
  max_nodes: number;
  max_edges: number;
  truncated: boolean;
  nodes: NetworkNode[];
  edges: NetworkEdge[];
  disclaimer: string;
}

export interface InvestigationReportResponse {
  generated_at: string;
  account_id: string;
  dataset_id: string;
  run_id: string | null;
  model_id: string | null;
  model_version: string | null;
  feature_version: string | null;
  dataset_fingerprint: string | null;
  model_score: number | null;
  score_display_label: string;
  prediction_source: PredictionSource | null;
  split_role: string;
  case: CaseRecord;
  summary: Record<string, number | string | null>;
  feature_comparisons: FeatureEvidenceItem[];
  evidence: EvidenceStatement[];
  evidence_summary?: StructuredEvidenceSummary | null;
  top_counterparties: CounterpartySummaryItem[];
  recent_transactions: TransactionItem[];
  notes: NoteItem[];
  limitations: string[];
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  sqlite_ready: boolean;
  parquet_ready: boolean;
  features_ready: boolean;
  models_registered: number;
  security_notice: string;
}
