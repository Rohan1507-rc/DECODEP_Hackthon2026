"""FastAPI application for MULEGUARD AI.

Exposes health, system status, dataset metadata, frozen model registry,
inference-only detection runs, paginated run predictions, and explicit
training-only audit reference labels.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from .config import AUDIT_LABEL_WARNING, SCORE_DISPLAY_LABEL, Settings, load_settings
from .db import MetadataStore, utc_now_iso
from .duck import DuckDataService
from .inference import InferenceService, RunConflictError, register_available_models
from .intelligence import (
    IntelligenceService,
    validate_account_id,
    validate_component_id,
    validate_node_id,
)
from .logging_setup import configure_logging, get_logger
from .reports import (
    KEY_FEATURE_SPECS,
    STANDARD_LIMITATIONS,
    build_evidence_statements,
    build_structured_evidence_summary,
    render_report_csv,
    render_report_markdown,
)
from .schemas import (
    AccountDossierResponse,
    AccountListItem,
    AccountListResponse,
    AuditReferenceItem,
    AuditReferenceResponse,
    CaseRecord,
    CaseStatusUpdate,
    CounterpartySummaryItem,
    CreateNoteRequest,
    CreateRunRequest,
    DatasetMetadataResponse,
    DatasetValidationResponse,
    EvidenceStatement,
    FeatureEvidenceItem,
    HealthResponse,
    InvestigationReportResponse,
    ModelListResponse,
    ModelSummary,
    MonthlyActivityPoint,
    NetworkEdge,
    NetworkNode,
    NetworkSubgraphResponse,
    NoteItem,
    OverviewResponse,
    PredictionItem,
    PredictionListResponse,
    RunListResponse,
    RunRecord,
    StructuredEvidenceSummary,
    SystemStatusResponse,
    TransactionItem,
    TransactionListResponse,
)

logger = get_logger("api")


def _to_model_summary(record: dict, models_dir) -> ModelSummary:
    m = record["manifest"]
    cv = m.get("cv_metrics") or {}
    agg = cv.get("aggregate_mean_std") or {}
    art_name = str(m.get("artifact_filename", ""))
    art_present = bool(art_name) and (models_dir / art_name).is_file()
    return ModelSummary(
        model_id=m["model_id"],
        model_version=m["model_version"],
        display_name=m["display_name"],
        algorithm=m["algorithm"],
        feature_version=m["feature_version"],
        feature_list_sha256=m["feature_list_sha256"],
        n_numeric_features=int(m["n_numeric_features"]),
        n_categorical_features=int(m["n_categorical_features"]),
        n_total_features=int(m["n_total_features"]),
        is_default=bool(m.get("is_default", False)),
        score_display_label=m.get("score_display_label", SCORE_DISPLAY_LABEL),
        calibration_status=m.get("calibration_status", "uncalibrated"),
        calibration_warning=m.get(
            "calibration_warning",
            "Scores are uncalibrated ranking outputs, NOT probabilities of criminal activity.",
        ),
        artifact_present=art_present,
        train_account_count=int(m.get("train_account_count", 0)),
        train_positive_count=int(m.get("train_positive_count", 0)),
        trained_at=str(m.get("trained_at", "")),
        cv_roc_auc_mean=(agg.get("roc_auc") or {}).get("mean"),
        cv_roc_auc_std=(agg.get("roc_auc") or {}).get("std"),
        cv_pr_auc_mean=(agg.get("pr_auc") or {}).get("mean"),
        cv_pr_auc_std=(agg.get("pr_auc") or {}).get("std"),
        cv_f1_mean=(agg.get("f1") or {}).get("mean"),
        notes=m.get("notes"),
    )


def _to_run_record(row: dict, runs_dir) -> RunRecord:
    snap = row.get("snapshot_filename")
    snap_ok = bool(snap) and (runs_dir / str(snap)).is_file()
    return RunRecord(
        run_id=row["run_id"],
        dataset_id=row["dataset_id"],
        model_id=row["model_id"],
        model_version=row["model_version"],
        feature_version=row["feature_version"],
        dataset_sha256=row["dataset_sha256"],
        status=row["status"],
        progress_pct=int(row["progress_pct"]),
        total_accounts=int(row["total_accounts"]),
        train_oof_count=int(row["train_oof_count"]),
        test_scored_count=int(row["test_scored_count"]),
        zero_tx_count=int(row["zero_tx_count"]),
        error_message=row.get("error_message"),
        started_at=row["started_at"],
        completed_at=row.get("completed_at"),
        score_display_label=SCORE_DISPLAY_LABEL,
        snapshot_available=snap_ok,
    )


def bootstrap_app_state(app: FastAPI, settings: Settings) -> None:
    store = MetadataStore(settings.sqlite_path)
    duck = DuckDataService(settings)
    inference = InferenceService(settings, store, duck)
    store.init_schema()

    if settings.transactions_parquet.is_file() and settings.account_features_parquet.is_file():
        try:
            meta = duck.read_dataset_metadata()
            meta["updated_at"] = utc_now_iso()
            store.upsert_dataset(meta)
        except Exception as exc:
            logger.warning(
                "Dataset bootstrap failed", extra={"extra_fields": {"error": str(exc)}}
            )
    register_available_models(settings, store)

    app.state.settings = settings
    app.state.store = store
    app.state.duck = duck
    app.state.inference = inference
    app.state.intelligence = IntelligenceService(settings, store)


def create_app(settings: Settings | None = None, run_async_jobs: bool = True) -> FastAPI:
    cfg = settings or load_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        bootstrap_app_state(app, cfg)
        logger.info(
            "Backend started",
            extra={"extra_fields": {"env": cfg.environment, "version": cfg.app_version}},
        )
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "MULEGUARD AI — An AI-assisted financial crime intelligence and "
            "mule-account detection platform for transaction analysis, behavioural "
            "risk assessment, network intelligence, and evidence-driven investigations."
        ),
        lifespan=lifespan,
    )
    app.state.run_async_jobs = run_async_jobs

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = uuid.uuid4().hex[:10]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "detail": "Request parameters failed validation.",
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": f"http_{exc.status_code}",
                "detail": str(exc.detail),
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled API error",
            extra={"extra_fields": {"request_id": req_id, "path": request.url.path}},
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected internal error occurred.",
                "request_id": req_id,
            },
        )

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        sqlite_ok = store.ping()
        pq_ok = s.transactions_parquet.is_file()
        feat_ok = s.account_features_parquet.is_file()
        models_cnt = len(store.list_models()) if sqlite_ok else 0
        overall: Literal["ok", "degraded"] = (
            "ok" if (sqlite_ok and pq_ok and feat_ok) else "degraded"
        )
        return HealthResponse(
            status=overall,
            service="muleguard-api",
            version=s.app_version,
            environment=s.environment,
            sqlite_ready=sqlite_ok,
            parquet_ready=pq_ok,
            features_ready=feat_ok,
            models_registered=models_cnt,
            security_notice="Local single-investigator workstation mode (no auth/TLS).",
        )

    @app.get("/api/system/status", response_model=SystemStatusResponse)
    def system_status(request: Request) -> SystemStatusResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        sqlite_ok = store.ping()
        ds = store.get_dataset(s.dataset_id) if sqlite_ok else None
        active = store.get_active_run() if sqlite_ok else None
        _, total_runs = store.list_runs(limit=1, offset=0) if sqlite_ok else ([], 0)
        models_cnt = len(store.list_models()) if sqlite_ok else 0
        return SystemStatusResponse(
            app_version=s.app_version,
            environment=s.environment,
            dataset_id=s.dataset_id,
            dataset_ready=ds is not None,
            transactions_ready=s.transactions_parquet.is_file(),
            features_ready=s.account_features_parquet.is_file(),
            sqlite_ready=sqlite_ok,
            oof_ready=s.oof_csv.is_file(),
            registered_models=models_cnt,
            active_run_id=active["run_id"] if active else None,
            total_runs=total_runs,
            duckdb_memory_limit=s.duckdb_memory_limit,
            duckdb_threads=s.duckdb_threads,
            score_display_label=SCORE_DISPLAY_LABEL,
            auth_mode="none_local_only",
        )

    @app.get("/api/dataset/metadata", response_model=DatasetMetadataResponse)
    def dataset_metadata(request: Request) -> DatasetMetadataResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        ds = store.get_dataset(s.dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Registered dataset metadata not found.")
        return DatasetMetadataResponse(**ds)

    @app.get("/api/models", response_model=ModelListResponse)
    def list_models(request: Request) -> ModelListResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        recs = store.list_models()
        items = [_to_model_summary(r, s.models_dir) for r in recs]
        return ModelListResponse(models=items, total=len(items))

    @app.get("/api/runs", response_model=RunListResponse)
    def list_runs(
        request: Request,
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> RunListResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        rows, total = store.list_runs(limit=limit, offset=offset)
        return RunListResponse(
            runs=[_to_run_record(r, s.runs_dir) for r in rows],
            total=total,
        )

    @app.get("/api/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str, request: Request) -> RunRecord:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        row = store.get_run(run_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Detection run not found.")
        return _to_run_record(row, s.runs_dir)

    @app.post("/api/runs", response_model=RunRecord, status_code=202)
    def create_run(body: CreateRunRequest, request: Request) -> RunRecord:
        s: Settings = request.app.state.settings
        inference: InferenceService = request.app.state.inference
        try:
            row = inference.start_run(
                model_id=body.model_id,
                dataset_id=body.dataset_id,
                run_async=bool(request.app.state.run_async_jobs),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RunConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _to_run_record(row, s.runs_dir)

    @app.get("/api/runs/{run_id}/predictions", response_model=PredictionListResponse)
    def list_run_predictions(
        run_id: str,
        request: Request,
        prediction_source: Literal["cv_oof", "frozen_baseline_v1"] | None = Query(default=None),
        q: str | None = Query(default=None, max_length=64),
        sort_dir: Literal["asc", "desc"] = Query(default="desc"),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> PredictionListResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Detection run not found.")
        if run["status"] != "completed" or not run.get("snapshot_filename"):
            raise HTTPException(
                status_code=409,
                detail=f"Predictions are not ready (run status: {run['status']}).",
            )
        snap_path = s.runs_dir / str(run["snapshot_filename"])
        try:
            rows, total = duck.query_run_predictions(
                snapshot_path=snap_path,
                limit=limit,
                offset=offset,
                prediction_source=prediction_source,
                account_query=q,
                sort_dir=sort_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return PredictionListResponse(
            run_id=run["run_id"],
            model_id=run["model_id"],
            model_version=run["model_version"],
            dataset_fingerprint=run["dataset_sha256"],
            feature_version=run["feature_version"],
            score_display_label=SCORE_DISPLAY_LABEL,
            total=total,
            limit=limit,
            offset=offset,
            items=[PredictionItem(**r) for r in rows],
        )

    @app.get("/api/audit/train-labels", response_model=AuditReferenceResponse)
    def audit_train_labels(
        request: Request,
        confirm_audit_mode: bool = Query(default=False),
        account_id: str | None = Query(default=None, pattern=r"^ACCT_[A-Za-z0-9_]+$"),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> AuditReferenceResponse:
        """Optional audit-only view of TRAINING labels (never exposes test labels)."""
        if not confirm_audit_mode:
            raise HTTPException(
                status_code=403,
                detail="Audit mode must be explicitly enabled with confirm_audit_mode=true.",
            )
        s: Settings = request.app.state.settings
        duck: DuckDataService = request.app.state.duck
        try:
            rows, total = duck.read_train_audit_labels(
                limit=limit,
                offset=offset,
                account_id=account_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return AuditReferenceResponse(
            dataset_id=s.dataset_id,
            warning=AUDIT_LABEL_WARNING,
            total=total,
            limit=limit,
            offset=offset,
            items=[AuditReferenceItem(**r, warning=AUDIT_LABEL_WARNING) for r in rows],
        )

    def _resolve_run(
        store: MetadataStore, s: Settings, run_id: str | None
    ) -> tuple[dict | None, object | None]:
        run = store.get_run(run_id) if run_id else store.get_latest_completed_run()
        if run is None or run["status"] != "completed" or not run.get("snapshot_filename"):
            return run, None
        snap = s.runs_dir / str(run["snapshot_filename"])
        return run, snap if snap.is_file() else None

    def _build_dossier(
        account_id: str,
        request: Request,
        run_id: str | None = None,
        confirm_audit_mode: bool = False,
    ) -> AccountDossierResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        feat_row = duck.get_account_features_row(account_id)
        if feat_row is None:
            raise HTTPException(status_code=404, detail="Account not found.")

        run, snap = _resolve_run(store, s, run_id)
        pred = duck.get_account_prediction(account_id, snap)
        pop_stats = duck.get_population_stats([spec[0] for spec in KEY_FEATURE_SPECS])
        tr_ids, _te_ids = duck.load_split_ids()
        split_role = (
            "TRAINING / EVALUATION REFERENCE"
            if account_id in tr_ids
            else "UNLABELLED TEST ACCOUNT"
        )

        feature_items = [
            FeatureEvidenceItem(
                feature=col,
                label=label,
                group=group,
                value=feat_row.get(col),
                population_median=pop_stats.get(col, {}).get("median"),
                population_p90=pop_stats.get(col, {}).get("p90"),
                unit=unit,
            )
            for col, label, group, unit in KEY_FEATURE_SPECS
        ]
        ev_raw = build_evidence_statements(
            feat_row=feat_row,
            pop_stats=pop_stats,
            model_score=float(pred["model_score"]) if pred else None,
            prediction_source=str(pred["prediction_source"]) if pred else None,
        )
        ev_summary_raw = build_structured_evidence_summary(
            feat_row=feat_row,
            pop_stats=pop_stats,
            model_score=float(pred["model_score"]) if pred else None,
            prediction_source=str(pred["prediction_source"]) if pred else None,
        )
        monthly = duck.query_account_monthly_activity(account_id)
        top_cps = duck.query_account_counterparties(account_id, limit=15)
        case = store.get_case(account_id)
        notes = store.list_notes(account_id)

        audit_is_mule = None
        audit_warning = None
        if confirm_audit_mode and account_id in tr_ids:
            lbls, _ = duck.read_train_audit_labels(limit=1, offset=0, account_id=account_id)
            if lbls:
                audit_is_mule = lbls[0]["is_mule"]
                audit_warning = AUDIT_LABEL_WARNING

        summary_keys = (
            "tx_cnt", "credit_cnt", "debit_cnt", "active_days", "span_days",
            "gross_credit_inr", "gross_debit_inr", "net_cashflow_inr",
            "reversal_cnt", "reversal_share", "reversal_abs_amt_inr",
            "distinct_cp_cnt", "shared_cp_cnt", "two_hop_peer_acct_cnt",
            "rapid_pass_through_cnt", "max_gap_days", "near_50k_structuring_share",
            "product_family", "kyc_compliant", "rural_branch", "account_age_at_cutoff_days",
        )
        cust_keys = (
            "customer_age_years", "rel_tenure_years", "pan_available",
            "aadhaar_available", "passport_available", "mobile_banking_flag",
            "internet_banking_flag", "customer_acct_cnt", "pin_mismatch_flag",
            "branch_cust_pin_mismatch", "kyc_before_open_flag",
        )
        return AccountDossierResponse(
            account_id=account_id,
            customer_id=feat_row.get("customer_id"),
            currency=str(feat_row.get("currency") or "INR"),
            run_id=run["run_id"] if run else None,
            model_id=run["model_id"] if run else None,
            model_version=(
                pred["model_version"]
                if pred
                else (run["model_version"] if run else None)
            ),
            feature_version=pred["feature_version"] if pred else None,
            dataset_fingerprint=pred["dataset_fingerprint"] if pred else None,
            model_score=float(pred["model_score"]) if pred else None,
            score_display_label=SCORE_DISPLAY_LABEL,
            prediction_source=pred["prediction_source"] if pred else None,
            prediction_timestamp=pred["prediction_timestamp"] if pred else None,
            split_role=pred["split_role"] if pred else split_role,
            has_tx=bool(int(feat_row.get("has_tx") or 0)),
            summary={k: feat_row.get(k) for k in summary_keys},
            customer_context={k: feat_row.get(k) for k in cust_keys},
            feature_comparisons=feature_items,
            evidence=[EvidenceStatement(**e) for e in ev_raw],
            evidence_summary=StructuredEvidenceSummary(**ev_summary_raw),
            monthly_activity=[MonthlyActivityPoint(**m) for m in monthly],
            top_counterparties=[CounterpartySummaryItem(**c) for c in top_cps],
            case=CaseRecord(**case),
            notes=[NoteItem(**n) for n in notes],
            limitations=list(STANDARD_LIMITATIONS),
            audit_is_mule=audit_is_mule,
            audit_warning=audit_warning,
        )

    @app.get("/api/overview", response_model=OverviewResponse)
    def overview(request: Request) -> OverviewResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        ds = store.get_dataset(s.dataset_id)
        if ds is None:
            raise HTTPException(status_code=404, detail="Registered dataset metadata not found.")
        models_cnt = len(store.list_models())
        run_rows, _ = store.list_runs(limit=10, offset=0)
        latest, snap = _resolve_run(store, s, None)
        analytics = duck.overview_analytics(snap)
        return OverviewResponse(
            dataset=DatasetMetadataResponse(**ds),
            models_available=models_cnt,
            latest_run=_to_run_record(latest, s.runs_dir) if latest else None,
            recent_runs=[_to_run_record(r, s.runs_dir) for r in run_rows],
            score_histogram_frozen=analytics["score_histogram_frozen"],
            score_histogram_oof=analytics["score_histogram_oof"],
            activity_buckets=analytics["activity_buckets"],
            yearly_tx_volume=analytics["yearly_tx_volume"],
            score_display_label=SCORE_DISPLAY_LABEL,
            disclaimer=(
                "Dataset counts reflect observed NFPC Phase 1 records. "
                "Model scores are uncalibrated triage rankings; cv_oof and "
                "frozen_baseline_v1 distributions are shown separately."
            ),
        )

    @app.post("/api/dataset/validate", response_model=DatasetValidationResponse)
    def revalidate_dataset(request: Request) -> DatasetValidationResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        checks = duck.revalidate_dataset()
        bad = (
            checks.get("tx_null_keys", 0) > 0
            or checks.get("cp_account_overlap", 0) > 0
            or checks.get("train_test_overlap", 0) > 0
        )
        status: Literal["verified", "warning", "failed"] = "failed" if bad else "verified"
        ds = store.get_dataset(s.dataset_id)
        checked_at = utc_now_iso()
        if ds:
            ds["validation_status"] = status
            ds["updated_at"] = checked_at
            store.upsert_dataset(ds)
        return DatasetValidationResponse(
            dataset_id=s.dataset_id,
            validation_status=status,
            checks=checks,
            checked_at=checked_at,
        )

    @app.get("/api/accounts", response_model=AccountListResponse)
    def list_accounts(
        request: Request,
        prediction_source: Literal["frozen_baseline_v1", "cv_oof"] = Query(
            default="frozen_baseline_v1"
        ),
        run_id: str | None = Query(default=None),
        q: str | None = Query(default=None, max_length=64),
        min_score: float | None = Query(default=None, ge=0.0, le=1.0),
        max_score: float | None = Query(default=None, ge=0.0, le=1.0),
        has_tx: bool | None = Query(default=None),
        case_status: Literal["open", "under_review", "escalated", "cleared"] | None = Query(
            default=None
        ),
        sort_by: Literal[
            "model_score", "tx_cnt", "distinct_cp_cnt",
            "gross_credit_inr", "gross_debit_inr", "account_id",
        ] = Query(default="model_score"),
        sort_dir: Literal["asc", "desc"] = Query(default="desc"),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        confirm_audit_mode: bool = Query(default=False),
    ) -> AccountListResponse:
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        run, snap = _resolve_run(store, s, run_id)
        cases_map = store.list_cases_map()
        rows, total = duck.query_accounts_enriched(
            snapshot_path=snap,
            prediction_source=prediction_source,
            cases_map=cases_map,
            q=q,
            min_score=min_score,
            max_score=max_score,
            has_tx=has_tx,
            case_status=case_status,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        # Never expose test labels; training labels only when explicitly opted into audit mode.
        if confirm_audit_mode and prediction_source == "cv_oof" and rows:
            lbls, _ = duck.read_train_audit_labels(limit=100_000, offset=0)
            lmap = {x["account_id"]: x["is_mule"] for x in lbls}
            for r in rows:
                if r["account_id"] in lmap:
                    r["audit_is_mule"] = lmap[r["account_id"]]
                    r["audit_warning"] = AUDIT_LABEL_WARNING

        return AccountListResponse(
            run_id=run["run_id"] if run else None,
            model_id=run["model_id"] if run else None,
            prediction_source_filter=prediction_source,
            score_display_label=SCORE_DISPLAY_LABEL,
            total=total,
            limit=limit,
            offset=offset,
            items=[AccountListItem(**r) for r in rows],
        )

    @app.get("/api/accounts/{account_id}", response_model=AccountDossierResponse)
    def get_account(
        account_id: str,
        request: Request,
        run_id: str | None = Query(default=None),
        confirm_audit_mode: bool = Query(default=False),
    ) -> AccountDossierResponse:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        return _build_dossier(account_id, request, run_id=run_id,
                              confirm_audit_mode=confirm_audit_mode)

    @app.get("/api/accounts/{account_id}/transactions", response_model=TransactionListResponse)
    def get_account_transactions(
        account_id: str,
        request: Request,
        txn_type: Literal["D", "C"] | None = Query(default=None),
        is_reversal: bool | None = Query(default=None),
        sort_dir: Literal["asc", "desc"] = Query(default="desc"),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> TransactionListResponse:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        duck: DuckDataService = request.app.state.duck
        rows, total = duck.query_account_transactions(
            account_id=account_id,
            limit=limit,
            offset=offset,
            txn_type=txn_type,
            is_reversal=is_reversal,
            sort_dir=sort_dir,
        )
        return TransactionListResponse(
            account_id=account_id,
            currency="INR",
            total=total,
            limit=limit,
            offset=offset,
            items=[TransactionItem(**r) for r in rows],
        )

    @app.patch("/api/accounts/{account_id}/case", response_model=CaseRecord)
    def update_case(
        account_id: str, body: CaseStatusUpdate, request: Request
    ) -> CaseRecord:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        duck: DuckDataService = request.app.state.duck
        store: MetadataStore = request.app.state.store
        if duck.get_account_features_row(account_id) is None:
            raise HTTPException(status_code=404, detail="Account not found.")
        rec = store.upsert_case(account_id, status=body.status, analyst_tag=body.analyst_tag)
        store.record_case_event(
            account_id,
            event_type="CASE_STATUS_UPDATED",
            summary=f"Case status set to '{body.status}'",
            detail=f"analyst_tag={body.analyst_tag}" if body.analyst_tag else None,
        )
        return CaseRecord(**rec)

    @app.post("/api/accounts/{account_id}/notes", response_model=NoteItem, status_code=201)
    def create_note(
        account_id: str, body: CreateNoteRequest, request: Request
    ) -> NoteItem:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        duck: DuckDataService = request.app.state.duck
        store: MetadataStore = request.app.state.store
        if duck.get_account_features_row(account_id) is None:
            raise HTTPException(status_code=404, detail="Account not found.")
        rec = store.add_note(account_id, body=body.body.strip(), author=body.author.strip())
        store.record_case_event(
            account_id,
            event_type="ANALYST_NOTE_ADDED",
            summary=f"Analyst note added by {body.author.strip()}",
            detail=body.body.strip()[:120],
            actor=body.author.strip(),
        )
        return NoteItem(**rec)

    @app.get("/api/accounts/{account_id}/case-history")
    def get_case_history(
        account_id: str,
        request: Request,
        limit: int = Query(default=50, ge=1, le=100),
    ) -> dict:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        store: MetadataStore = request.app.state.store
        events = store.list_case_events(account_id, limit=limit)
        return {
            "account_id": account_id,
            "label": "Investigation Activity History (Local SQLite)",
            "total": len(events),
            "events": events,
        }

    @app.get("/api/network/subgraph", response_model=NetworkSubgraphResponse)
    def network_subgraph(
        request: Request,
        seed: str = Query(..., min_length=5, max_length=200),
        hops: int = Query(default=2, ge=1, le=2),
        max_nodes: int = Query(default=120, ge=2, le=250),
        max_edges: int = Query(default=250, ge=1, le=400),
        run_id: str | None = Query(default=None),
    ) -> NetworkSubgraphResponse:
        seeds = [x.strip() for x in seed.split(",") if x.strip()]
        if not seeds or len(seeds) > 5:
            raise HTTPException(status_code=422, detail="Provide 1 to 5 comma-separated seeds.")
        for aid in seeds:
            if not aid.startswith("ACCT_") or not aid.replace("_", "").isalnum():
                raise HTTPException(status_code=422, detail=f"Invalid seed account ID: {aid}")
        s: Settings = request.app.state.settings
        store: MetadataStore = request.app.state.store
        duck: DuckDataService = request.app.state.duck
        _run, snap = _resolve_run(store, s, run_id)
        sub = duck.query_bipartite_subgraph(
            seed_accounts=seeds,
            hops=hops,
            max_nodes=max_nodes,
            max_edges=max_edges,
            snapshot_path=snap,
        )
        return NetworkSubgraphResponse(
            seeds=seeds,
            hops=hops,
            max_nodes=max_nodes,
            max_edges=max_edges,
            truncated=bool(sub["truncated"]),
            nodes=[NetworkNode(**n) for n in sub["nodes"]],
            edges=[NetworkEdge(**e) for e in sub["edges"]],
            disclaimer=(
                "Bounded bipartite subgraph (ACCOUNT <-> COUNTERPARTY). "
                "CP_* nodes are external/pseudo counterparties, never bank accounts."
            ),
        )

    @app.get("/api/reports/{account_id}", response_model=InvestigationReportResponse)
    def get_report(
        account_id: str,
        request: Request,
        run_id: str | None = Query(default=None),
    ) -> InvestigationReportResponse:
        if not account_id.startswith("ACCT_") or not account_id.replace("_", "").isalnum():
            raise HTTPException(status_code=422, detail="Invalid account_id format.")
        s: Settings = request.app.state.settings
        duck: DuckDataService = request.app.state.duck
        dossier = _build_dossier(account_id, request, run_id=run_id, confirm_audit_mode=False)
        txns, _ = duck.query_account_transactions(account_id, limit=20, offset=0, sort_dir="desc")
        return InvestigationReportResponse(
            generated_at=utc_now_iso(),
            account_id=dossier.account_id,
            dataset_id=s.dataset_id,
            run_id=dossier.run_id,
            model_id=dossier.model_id,
            model_version=dossier.model_version,
            feature_version=dossier.feature_version,
            dataset_fingerprint=dossier.dataset_fingerprint,
            model_score=dossier.model_score,
            score_display_label=dossier.score_display_label,
            prediction_source=dossier.prediction_source,
            split_role=dossier.split_role,
            case=dossier.case,
            summary=dossier.summary,
            feature_comparisons=dossier.feature_comparisons,
            evidence=dossier.evidence,
            evidence_summary=dossier.evidence_summary,
            top_counterparties=dossier.top_counterparties,
            recent_transactions=[TransactionItem(**t) for t in txns],
            notes=dossier.notes,
            limitations=dossier.limitations,
        )

    @app.get("/api/reports/{account_id}/export")
    def export_report(
        account_id: str,
        request: Request,
        format: Literal["md", "json", "csv"] = Query(default="md"),
        run_id: str | None = Query(default=None),
    ) -> Response:
        rep = get_report(account_id, request, run_id=run_id).model_dump()
        store: MetadataStore = request.app.state.store
        intel: IntelligenceService = request.app.state.intelligence
        rep["operating_mode"] = (
            "NFPC_RESEARCH"
            if intel.settings.transactions_parquet.is_file()
            else "SYNTHETIC_DEMONSTRATION"
        )
        rep["case_history"] = store.list_case_events(account_id, limit=25)
        store.record_case_event(
            account_id,
            event_type="REPORT_EXPORTED",
            summary=f"Exported {format.upper()} investigation report",
        )
        safe_id = "".join(ch for ch in account_id if ch.isalnum() or ch == "_")
        if format == "json":
            return Response(
                content=JSONResponse(content=rep).body,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{safe_id}_report.json"'},
            )
        if format == "csv":
            return Response(
                content=render_report_csv(rep),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{safe_id}_report.csv"'},
            )
        return Response(
            content=render_report_markdown(rep),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_id}_report.md"'},
        )

    # ── Phase 5B: Intelligence Integration APIs ───────────────────────────────
    @app.get("/api/intelligence/overview")
    def intelligence_overview(request: Request) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        return intel.get_intelligence_overview()

    @app.get("/api/intelligence/networks")
    def intelligence_networks(
        request: Request,
        min_shared_cp: int = Query(default=3, ge=2, le=3),
        q: str | None = Query(default=None, max_length=40),
        min_priority: float | None = Query(default=None, ge=0.0, le=1.0),
        split_coverage: str | None = Query(default=None, max_length=40),
        sort_by: str = Query(default="cluster_priority_score", max_length=40),
        sort_dir: Literal["asc", "desc"] = Query(default="desc"),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        return intel.list_networks(
            min_shared_cp=min_shared_cp,
            q=q,
            min_priority=min_priority,
            split_coverage=split_coverage,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/intelligence/networks/compare")
    def intelligence_networks_compare(
        request: Request,
        component_ids: str = Query(..., min_length=6, max_length=200),
        min_shared_cp: int = Query(default=3, ge=2, le=3),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        raw_ids = [part.strip() for part in component_ids.split(",") if part.strip()]
        try:
            return intel.compare_networks(raw_ids, min_shared_cp=min_shared_cp)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/intelligence/networks/{component_id}")
    def intelligence_network_dossier(
        component_id: str,
        request: Request,
        min_shared_cp: int = Query(default=3, ge=2, le=3),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            cid = validate_component_id(component_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        dossier = intel.get_network_dossier(cid, min_shared_cp=min_shared_cp)
        if dossier is None:
            raise HTTPException(status_code=404, detail="Candidate network not found.")
        return dossier

    @app.get("/api/intelligence/networks/{component_id}/report")
    def intelligence_network_report(
        component_id: str,
        request: Request,
        min_shared_cp: int = Query(default=3, ge=2, le=3),
    ) -> dict:
        return intelligence_network_dossier(component_id, request, min_shared_cp=min_shared_cp)

    @app.get("/api/intelligence/networks/{component_id}/export")
    def intelligence_network_export(
        component_id: str,
        request: Request,
        format: Literal["md", "json", "csv"] = Query(default="md"),
        min_shared_cp: int = Query(default=3, ge=2, le=3),
    ) -> Response:
        dossier = intelligence_network_dossier(component_id, request, min_shared_cp=min_shared_cp)
        intel: IntelligenceService = request.app.state.intelligence
        safe_id = "".join(ch for ch in dossier["component_id"] if ch.isalnum() or ch == "_")
        if format == "json":
            return Response(
                content=JSONResponse(content=dossier).body,
                media_type="application/json",
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="{safe_id}_min{min_shared_cp}_report.json"'
                    )
                },
            )
        if format == "csv":
            return Response(
                content=intel.render_network_csv(dossier),
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="{safe_id}_min{min_shared_cp}_members.csv"'
                    )
                },
            )
        return Response(
            content=intel.render_network_markdown(dossier),
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{safe_id}_min{min_shared_cp}_report.md"'
                )
            },
        )

    @app.get("/api/intelligence/accounts/{account_id}")
    def intelligence_account(
        account_id: str,
        request: Request,
        include_occlusion: bool = Query(default=True),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_intelligence(aid, include_occlusion=include_occlusion)
        if data is None:
            raise HTTPException(status_code=404, detail="Account intelligence not found.")
        return data

    @app.get("/api/intelligence/accounts/{account_id}/flow")
    def intelligence_account_flow(
        account_id: str,
        request: Request,
        match_window_hours: int = Query(default=24, ge=1, le=168),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_flow(
            aid, match_window_hours=match_window_hours, limit=limit
        )
        if data is None:
            raise HTTPException(status_code=404, detail="Account flow data not found.")
        return data

    @app.get("/api/intelligence/accounts/{account_id}/evidence")
    def intelligence_account_evidence(
        account_id: str,
        request: Request,
        evidence_type: str | None = Query(default=None, max_length=40),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_intelligence(aid, include_occlusion=True)
        if data is None:
            raise HTTPException(status_code=404, detail="Account evidence not found.")
        exp = data["explanation_v2"]
        items = exp["items"]
        if evidence_type:
            et = evidence_type.strip().upper()
            items = [it for it in items if it["evidence_type"] == et]
        return {
            "account_id": aid,
            "schema_version": exp["schema_version"],
            "total": len(items),
            "evidence_by_type": exp["evidence_by_type"],
            "items": items,
        }

    @app.get("/api/intelligence/accounts/{account_id}/timeline")
    def intelligence_account_timeline(
        account_id: str,
        request: Request,
        limit: int = Query(default=50, ge=1, le=100),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_timeline(aid, limit=limit)
        if data is None:
            raise HTTPException(status_code=404, detail="Account timeline not found.")
        return data

    @app.get("/api/intelligence/accounts/{account_id}/export")
    def intelligence_account_export(
        account_id: str,
        request: Request,
        format: Literal["md", "json", "csv"] = Query(default="md"),
    ) -> Response:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_intelligence(aid, include_occlusion=True)
        if data is None:
            raise HTTPException(status_code=404, detail="Account intelligence not found.")
        safe_id = "".join(ch for ch in aid if ch.isalnum() or ch == "_")
        if format == "json":
            return Response(
                content=JSONResponse(content=data).body,
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_id}_intel_v2.json"'
                },
            )
        if format == "csv":
            return Response(
                content=intel.render_account_v2_csv(data),
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{safe_id}_evidence_v2.csv"'
                },
            )
        return Response(
            content=intel.render_account_v2_markdown(data),
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_id}_intel_v2.md"'
            },
        )

    @app.get("/api/intelligence/path")
    def intelligence_bipartite_path(
        request: Request,
        start_id: str = Query(..., min_length=4, max_length=40),
        end_id: str = Query(..., min_length=4, max_length=40),
        max_hops: int = Query(default=4, ge=1, le=4),
    ) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            s_id = validate_node_id(start_id)
            e_id = validate_node_id(end_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not intel.settings.transactions_parquet.is_file():
            raise HTTPException(status_code=503, detail="Transactions Parquet unavailable.")
        return intel.find_bipartite_path(s_id, e_id, max_hops=max_hops)

    @app.get("/api/intelligence/accounts/{account_id}/heatmap")
    def intelligence_account_heatmap(account_id: str, request: Request) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        try:
            aid = validate_account_id(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        data = intel.get_account_heatmap(aid)
        if data is None:
            raise HTTPException(status_code=404, detail="Heatmap data unavailable.")
        return data

    @app.get("/api/intelligence/evaluation/curves")
    def intelligence_evaluation_curves(request: Request) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        return intel.get_evaluation_curves()

    @app.get("/api/intelligence/benchmarks")
    def intelligence_benchmarks(request: Request) -> dict:
        intel: IntelligenceService = request.app.state.intelligence
        return intel.get_benchmarks_summary()

    return app


app = create_app()
