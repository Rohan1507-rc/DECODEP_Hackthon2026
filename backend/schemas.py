"""Pydantic v2 request and response contracts for Stage 2–3 endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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
    prediction_source: Literal["cv_oof", "frozen_baseline_v1"]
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
