"""Pydantic v2 request and response contracts for the MULEGUARD AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CaseStatus = Literal["open", "under_review", "escalated", "insufficient_evidence", "cleared"]
PredictionSource = Literal["cv_oof", "frozen_baseline_v1"]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    environment: str
    sqlite_ready: bool
    parquet_ready: bool
    features_ready: bool
    models_registered: int
    security_notice: str


class SystemStatusResponse(BaseModel):
    app_version: str
    environment: str
    dataset_id: str
    dataset_ready: bool
    transactions_ready: bool
    features_ready: bool
    sqlite_ready: bool
    oof_ready: bool
    registered_models: int
    active_run_id: str | None
    total_runs: int
    duckdb_memory_limit: str
    duckdb_threads: int
    score_display_label: str
    auth_mode: str


class DatasetMetadataResponse(BaseModel):
    dataset_id: str
    display_name: str
    source_alias: str
    currency: str
    transaction_count: int
    account_count: int
    active_account_count: int
    zero_tx_account_count: int
    counterparty_count: int
    train_account_count: int
    test_account_count: int
    min_timestamp: str | None
    max_timestamp: str | None
    sha256_transactions: str | None
    sha256_features: str | None
    validation_status: str
    processing_status: str
    updated_at: str


class DatasetValidationResponse(BaseModel):
    dataset_id: str
    validation_status: Literal["verified", "warning", "failed"]
    checks: dict[str, int]
    checked_at: str


class ModelSummary(BaseModel):
    model_id: str
    model_version: str
    display_name: str
    algorithm: str
    feature_version: str
    feature_list_sha256: str
    n_numeric_features: int
    n_categorical_features: int
    n_total_features: int
    is_default: bool
    score_display_label: str
    calibration_status: str
    calibration_warning: str
    artifact_present: bool
    train_account_count: int
    train_positive_count: int
    trained_at: str
    cv_roc_auc_mean: float | None = None
    cv_roc_auc_std: float | None = None
    cv_pr_auc_mean: float | None = None
    cv_pr_auc_std: float | None = None
    cv_f1_mean: float | None = None
    notes: str | None = None


class ModelListResponse(BaseModel):
    models: list[ModelSummary]
    total: int


class CreateRunRequest(BaseModel):
    model_id: str = Field(..., min_length=3, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    dataset_id: str = Field(default="nfpc-phase1", pattern=r"^[a-zA-Z0-9_-]+$")


class RunRecord(BaseModel):
    run_id: str
    dataset_id: str
    model_id: str
    model_version: str
    feature_version: str
    dataset_sha256: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_pct: int
    total_accounts: int
    train_oof_count: int
    test_scored_count: int
    zero_tx_count: int
    error_message: str | None = None
    started_at: str
    completed_at: str | None = None
    score_display_label: str = "MODEL SCORE (UNCALIBRATED)"
    snapshot_available: bool = False


class RunListResponse(BaseModel):
    runs: list[RunRecord]
    total: int


class PredictionItem(BaseModel):
    account_id: str
    model_version: str
    dataset_fingerprint: str
    feature_version: str
    prediction_source: PredictionSource
    prediction_timestamp: str
    model_score: float
    score_display_label: str
    split_role: Literal["TRAINING / EVALUATION REFERENCE", "UNLABELLED TEST ACCOUNT"]
    has_tx: bool
    rank: int


class PredictionListResponse(BaseModel):
    run_id: str
    model_id: str
    model_version: str
    dataset_fingerprint: str
    feature_version: str
    score_display_label: str
    total: int
    limit: int
    offset: int
    items: list[PredictionItem]


class AuditReferenceItem(BaseModel):
    account_id: str
    is_mule: int
    warning: str = "Audit Reference — Not a Model Prediction."


class AuditReferenceResponse(BaseModel):
    dataset_id: str
    split: Literal["train_only"] = "train_only"
    warning: str = "Audit Reference — Not a Model Prediction."
    total: int
    limit: int
    offset: int
    items: list[AuditReferenceItem]


class ScoreBin(BaseModel):
    bucket: str
    low: float
    high: float
    count: int


class ActivityBucket(BaseModel):
    tier: str
    accounts: int


class YearlyVolume(BaseModel):
    year: str
    tx_count: int


class OverviewResponse(BaseModel):
    dataset: DatasetMetadataResponse
    models_available: int
    latest_run: RunRecord | None
    recent_runs: list[RunRecord]
    score_histogram_frozen: list[ScoreBin]
    score_histogram_oof: list[ScoreBin]
    activity_buckets: list[ActivityBucket]
    yearly_tx_volume: list[YearlyVolume]
    score_display_label: str
    disclaimer: str


class AccountListItem(BaseModel):
    account_id: str
    model_score: float | None
    score_display_label: str
    prediction_source: PredictionSource | None
    split_role: Literal["TRAINING / EVALUATION REFERENCE", "UNLABELLED TEST ACCOUNT"]
    rank: int | None
    has_tx: bool
    tx_cnt: int
    distinct_cp_cnt: int
    gross_credit_inr: float
    gross_debit_inr: float
    reversal_cnt: int
    shared_cp_cnt: int
    two_hop_peer_acct_cnt: int
    case_status: CaseStatus
    audit_is_mule: int | None = None
    audit_warning: str | None = None


class AccountListResponse(BaseModel):
    run_id: str | None
    model_id: str | None
    prediction_source_filter: str
    score_display_label: str
    total: int
    limit: int
    offset: int
    items: list[AccountListItem]


class FeatureEvidenceItem(BaseModel):
    feature: str
    label: str
    group: str
    value: float | str | None
    population_median: float | None = None
    population_p90: float | None = None
    unit: str = ""
    fact_type: Literal["measured"] = "measured"


class EvidenceStatement(BaseModel):
    title: str
    detail: str
    fact_type: Literal["measured", "interpretation"]
    severity: Literal["high", "elevated", "info"]


class StructuredEvidenceItem(BaseModel):
    title: str
    detail: str
    metric_label: str
    metric_value: str
    comparison_context: str
    relevance: str
    fact_type: Literal["measured", "interpretation"]


class StructuredEvidenceSummary(BaseModel):
    positive_risk_evidence: list[StructuredEvidenceItem]
    counter_evidence: list[StructuredEvidenceItem]
    missing_or_insufficient_evidence: list[StructuredEvidenceItem]
    note: str


class MonthlyActivityPoint(BaseModel):
    month: str
    tx_count: int
    gross_credit_inr: float
    gross_debit_inr: float
    reversal_count: int


class CounterpartySummaryItem(BaseModel):
    counterparty_id: str
    txn_count: int
    credit_count: int
    debit_count: int
    gross_credit_inr: float
    gross_debit_inr: float
    reversal_count: int
    shared_account_count: int
    direction: Literal["credit", "debit", "bidirectional"]


class CaseRecord(BaseModel):
    account_id: str
    status: CaseStatus
    analyst_tag: str | None = None
    updated_at: str | None = None


class CaseStatusUpdate(BaseModel):
    status: CaseStatus
    analyst_tag: str | None = Field(default=None, max_length=64)


class NoteItem(BaseModel):
    note_id: int
    account_id: str
    author: str
    body: str
    created_at: str


class CreateNoteRequest(BaseModel):
    body: str = Field(..., min_length=1, max_length=4000)
    author: str = Field(default="investigator", min_length=1, max_length=64)


class AccountDossierResponse(BaseModel):
    account_id: str
    customer_id: str | None
    currency: str
    run_id: str | None
    model_id: str | None
    model_version: str | None
    feature_version: str | None
    dataset_fingerprint: str | None
    model_score: float | None
    score_display_label: str
    prediction_source: PredictionSource | None
    prediction_timestamp: str | None
    split_role: Literal["TRAINING / EVALUATION REFERENCE", "UNLABELLED TEST ACCOUNT"]
    has_tx: bool
    summary: dict[str, float | int | str | None]
    customer_context: dict[str, float | int | str | None]
    feature_comparisons: list[FeatureEvidenceItem]
    evidence: list[EvidenceStatement]
    evidence_summary: StructuredEvidenceSummary | None = None
    monthly_activity: list[MonthlyActivityPoint]
    top_counterparties: list[CounterpartySummaryItem]
    case: CaseRecord
    notes: list[NoteItem]
    limitations: list[str]
    audit_is_mule: int | None = None
    audit_warning: str | None = None


class TransactionItem(BaseModel):
    transaction_id: str
    transaction_timestamp: str
    txn_type: str
    amount: float
    signed_amount: float
    is_reversal: bool
    currency: str
    channel: str
    mcc_code: int
    counterparty_id: str


class TransactionListResponse(BaseModel):
    account_id: str
    currency: str
    total: int
    limit: int
    offset: int
    items: list[TransactionItem]


class NetworkNode(BaseModel):
    id: str
    node_type: Literal["account", "counterparty"]
    is_seed: bool
    label: str
    degree_in_view: int
    model_score: float | None = None
    prediction_source: PredictionSource | None = None


class NetworkEdge(BaseModel):
    id: str
    source: str
    target: str
    account_id: str
    counterparty_id: str
    txn_count: int
    credit_count: int
    debit_count: int
    gross_credit_inr: float
    gross_debit_inr: float
    net_signed_inr: float
    reversal_count: int
    direction: Literal["credit", "debit", "bidirectional"]
    currency: str
    first_ts: str | None
    last_ts: str | None


class NetworkSubgraphResponse(BaseModel):
    seeds: list[str]
    hops: int
    max_nodes: int
    max_edges: int
    truncated: bool
    nodes: list[NetworkNode]
    edges: list[NetworkEdge]
    disclaimer: str


class InvestigationReportResponse(BaseModel):
    generated_at: str
    account_id: str
    dataset_id: str
    run_id: str | None
    model_id: str | None
    model_version: str | None
    feature_version: str | None
    dataset_fingerprint: str | None
    model_score: float | None
    score_display_label: str
    prediction_source: PredictionSource | None
    split_role: str
    case: CaseRecord
    summary: dict[str, float | int | str | None]
    feature_comparisons: list[FeatureEvidenceItem]
    evidence: list[EvidenceStatement]
    evidence_summary: StructuredEvidenceSummary | None = None
    top_counterparties: list[CounterpartySummaryItem]
    recent_transactions: list[TransactionItem]
    notes: list[NoteItem]
    limitations: list[str]
