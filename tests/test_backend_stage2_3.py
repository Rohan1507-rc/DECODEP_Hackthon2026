"""Tests for Stage 2–3 FastAPI backend, model registry, and inference separation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from aml.nfpc_data import build_transaction_parquet, open_duckdb, register_nfpc_views  # noqa: E402
from aml.nfpc_features import build_nfpc_account_features  # noqa: E402
from backend.config import AUDIT_LABEL_WARNING, SCORE_DISPLAY_LABEL, Settings  # noqa: E402
from backend.db import MetadataStore  # noqa: E402
from backend.inference import (  # noqa: E402
    ModelRegistrationError,
    validate_feature_compatibility,
)
from backend.main import create_app  # noqa: E402
from scripts.train_nfpc_model import (  # noqa: E402
    BALANCE_COLS,
    fit_and_save_model,
    sha256_file,
)
from tests.test_nfpc_data import _write_nfpc_fixture  # noqa: E402


def _build_stage2_3_env(tmp_path: Path) -> Settings:
    """Create a tiny self-contained NFPC Parquet + frozen model test environment."""
    raw = _write_nfpc_fixture(tmp_path / "raw")
    work = tmp_path / "work"
    tx_pq = work / "parquet" / "transactions.parquet"
    feat_pq = work / "features" / "account_features.parquet"
    models_dir = work / "models"
    oof_csv = models_dir / "nfpc_baseline_oof.csv"
    models_dir.mkdir(parents=True, exist_ok=True)

    build_transaction_parquet(raw, tx_pq, memory_limit="256MB", threads=2)
    con = open_duckdb(memory_limit="256MB", threads=2, temp_directory=work / "duckdb_tmp")
    try:
        register_nfpc_views(con, raw, tx_parquet=tx_pq)
        feats_df = build_nfpc_account_features(con, out_parquet=feat_pq)
        train_labels = con.execute(
            "SELECT account_id, is_mule FROM train_targets ORDER BY account_id"
        ).df()
    finally:
        con.close()

    # Deterministic OOF scores strictly for the 3 training accounts (distinct from model output).
    oof_df = pd.DataFrame([
        {"account_id": "ACCT_001", "is_mule": 1, "fold": 0, "score_hgb_all_114": 0.9123,
         "score_hgb_no_balances_108": 0.8801},
        {"account_id": "ACCT_002", "is_mule": 0, "fold": 0, "score_hgb_all_114": 0.1111,
         "score_hgb_no_balances_108": 0.1222},
        {"account_id": "ACCT_003", "is_mule": 0, "fold": 1, "score_hgb_all_114": 0.0444,
         "score_hgb_no_balances_108": 0.0555},
    ])
    oof_df.to_csv(oof_csv, index=False)

    # Fit tiny fast HGB models on train rows only.
    train_df = train_labels.merge(feats_df, on="account_id", how="inner")
    hashes = {
        "transactions_parquet_sha256": sha256_file(tx_pq),
        "account_features_parquet_sha256": sha256_file(feat_pq),
    }
    tiny_params = dict(
        max_leaf_nodes=4, learning_rate=0.2, max_iter=10, min_samples_leaf=1,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    )
    fit_and_save_model(
        train_df=train_df,
        spec={
            "model_id": "hgb_all_114_v1",
            "model_version": "1.0.0",
            "display_name": "HGB All 114 (Test)",
            "oof_score_col": "score_hgb_all_114",
            "dropped_cols": (),
            "is_default": True,
            "notes": "Test fixture model.",
        },
        models_dir=models_dir,
        dataset_hashes=hashes,
        cv_metrics={"aggregate_mean_std": {"roc_auc": {"mean": 0.9, "std": 0.02}}},
        hgb_params=tiny_params,
    )
    fit_and_save_model(
        train_df=train_df,
        spec={
            "model_id": "hgb_no_balances_108_v1",
            "model_version": "1.0.0",
            "display_name": "HGB No Balances (Test)",
            "oof_score_col": "score_hgb_no_balances_108",
            "dropped_cols": BALANCE_COLS,
            "is_default": False,
            "notes": "Test fixture balance-ablated model.",
        },
        models_dir=models_dir,
        dataset_hashes=hashes,
        cv_metrics={"aggregate_mean_std": {"roc_auc": {"mean": 0.89, "std": 0.03}}},
        hgb_params=tiny_params,
    )

    return Settings(
        work_dir=work,
        raw_dir=raw,
        duckdb_memory_limit="256MB",
        duckdb_threads=2,
    )


def test_health_status_metadata_and_no_path_leakage(tmp_path: Path) -> None:
    cfg = _build_stage2_3_env(tmp_path)
    app = create_app(settings=cfg, run_async_jobs=False)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["sqlite_ready"] is True
        assert body["parquet_ready"] is True
        assert body["features_ready"] is True
        assert body["models_registered"] == 2
        assert str(tmp_path) not in h.text

        st = client.get("/api/system/status")
        assert st.status_code == 200
        assert st.json()["score_display_label"] == SCORE_DISPLAY_LABEL
        assert st.json()["auth_mode"] == "none_local_only"
        assert str(tmp_path) not in st.text

        meta = client.get("/api/dataset/metadata")
        assert meta.status_code == 200
        md = meta.json()
        assert md["transaction_count"] == 7
        assert md["account_count"] == 4
        assert md["zero_tx_account_count"] == 1
        assert md["train_account_count"] == 3
        assert md["test_account_count"] == 1
        assert str(tmp_path) not in meta.text

        models = client.get("/api/models")
        assert models.status_code == 200
        assert models.json()["total"] == 2
        ids = {m["model_id"] for m in models.json()["models"]}
        assert ids == {"hgb_all_114_v1", "hgb_no_balances_108_v1"}


def test_run_inference_oof_and_frozen_separation_and_label_guard(tmp_path: Path) -> None:
    cfg = _build_stage2_3_env(tmp_path)
    app = create_app(settings=cfg, run_async_jobs=False)
    with TestClient(app) as client:
        resp = client.post(
            "/api/runs",
            json={"model_id": "hgb_all_114_v1", "dataset_id": "nfpc-phase1"},
        )
        assert resp.status_code == 202
        run = resp.json()
        assert run["status"] == "completed"
        assert run["total_accounts"] == 4
        assert run["train_oof_count"] == 3
        assert run["test_scored_count"] == 1
        assert run["zero_tx_count"] == 1
        assert run["snapshot_available"] is True
        run_id = run["run_id"]

        # Retrieve paginated predictions: must NEVER contain `is_mule`.
        preds_resp = client.get(f"/api/runs/{run_id}/predictions?limit=10&offset=0")
        assert preds_resp.status_code == 200
        assert "is_mule" not in preds_resp.text
        pdata = preds_resp.json()
        assert pdata["score_display_label"] == SCORE_DISPLAY_LABEL
        assert pdata["total"] == 4
        by_id = {item["account_id"]: item for item in pdata["items"]}

        # Training accounts MUST serve exact cv_oof scores, not in-sample model outputs.
        assert by_id["ACCT_001"]["prediction_source"] == "cv_oof"
        assert by_id["ACCT_001"]["split_role"] == "TRAINING / EVALUATION REFERENCE"
        assert by_id["ACCT_001"]["model_score"] == pytest.approx(0.9123)
        assert by_id["ACCT_003"]["has_tx"] is False
        assert by_id["ACCT_003"]["prediction_source"] == "cv_oof"
        assert by_id["ACCT_003"]["model_score"] == pytest.approx(0.0444)

        # Unlabelled test account MUST be scored by frozen_baseline_v1.
        assert by_id["ACCT_004"]["prediction_source"] == "frozen_baseline_v1"
        assert by_id["ACCT_004"]["split_role"] == "UNLABELLED TEST ACCOUNT"
        assert 0.0 <= by_id["ACCT_004"]["model_score"] <= 1.0

        # Filtering by prediction_source works cleanly.
        test_only = client.get(
            f"/api/runs/{run_id}/predictions?prediction_source=frozen_baseline_v1"
        ).json()
        assert test_only["total"] == 1
        assert test_only["items"][0]["account_id"] == "ACCT_004"

        # Audit label endpoint requires explicit opt-in and never returns test account ACCT_004.
        assert client.get("/api/audit/train-labels").status_code == 403
        audit = client.get("/api/audit/train-labels?confirm_audit_mode=true").json()
        assert audit["warning"] == AUDIT_LABEL_WARNING
        audit_ids = {i["account_id"] for i in audit["items"]}
        assert audit_ids == {"ACCT_001", "ACCT_002", "ACCT_003"}
        assert "ACCT_004" not in audit_ids

        # Run persists in list and detail endpoints.
        runs = client.get("/api/runs").json()
        assert runs["total"] == 1
        assert runs["runs"][0]["run_id"] == run_id
        assert client.get(f"/api/runs/{run_id}").status_code == 200


def test_invalid_requests_missing_artifact_and_db_error(tmp_path: Path) -> None:
    cfg = _build_stage2_3_env(tmp_path)
    app = create_app(settings=cfg, run_async_jobs=False)
    with TestClient(app) as client:
        # Unknown model -> 404
        assert client.post("/api/runs", json={"model_id": "nonexistent_v1"}).status_code == 404
        # Invalid regex -> 422
        assert client.post("/api/runs", json={"model_id": "bad;drop table"}).status_code == 422
        # Unknown run -> 404
        assert client.get("/api/runs/run_missing").status_code == 404
        # Invalid pagination -> 422
        assert client.get("/api/runs?limit=500").status_code == 422

        # Missing artifact file fails cleanly with 404.
        (cfg.models_dir / "hgb_all_114_v1.joblib").unlink()
        assert client.post("/api/runs", json={"model_id": "hgb_all_114_v1"}).status_code == 404

    # Feature-column compatibility rejects missing columns and target/leaky columns.
    with pytest.raises(ModelRegistrationError, match="missing"):
        validate_feature_compatibility(
            pd.DataFrame({"a": [1]}), {"ordered_cols": ["a", "missing_col"]}
        )
    with pytest.raises(ModelRegistrationError, match="is_mule"):
        validate_feature_compatibility(
            pd.DataFrame({"is_mule": [0]}), {"ordered_cols": ["is_mule"]}
        )
    with pytest.raises(ValueError, match="Leaky columns"):
        validate_feature_compatibility(
            pd.DataFrame({"freeze_date": [None]}), {"ordered_cols": ["freeze_date"]}
        )

    # Corrupted/unwritable SQLite path degrades ping() safely without throwing.
    bad_db = MetadataStore(tmp_path / "existing_dir")
    (tmp_path / "existing_dir").mkdir()
    assert bad_db.ping() is False

    # Invalid manifest is skipped without crashing registration.
    (cfg.models_dir / "broken.manifest.json").write_text(json.dumps({"bad": 1}), encoding="utf-8")
    app2 = create_app(settings=cfg, run_async_jobs=False)
    with TestClient(app2) as client2:
        assert client2.get("/api/models").json()["total"] == 2
        assert np.isfinite(1.0)
