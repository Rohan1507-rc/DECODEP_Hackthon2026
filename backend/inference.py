"""Inference-only model registry and immutable detection-run engine.

Never trains or modifies models during dashboard use.
- Training accounts strictly receive out-of-fold scores (`prediction_source='cv_oof'`).
- Unlabelled test accounts strictly receive frozen-model scores
  (`prediction_source='frozen_baseline_v1'`).
- Labels (`is_mule`) are never read during inference or included in prediction outputs.
"""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aml.nfpc_data import assert_no_leaky_columns

from .config import SCORE_DISPLAY_LABEL, Settings
from .db import MetadataStore, utc_now_iso
from .duck import DuckDataService
from .logging_setup import get_logger

logger = get_logger("inference")


class ModelRegistrationError(RuntimeError):
    """Raised when a model manifest or artifact is invalid or incompatible."""


class RunConflictError(RuntimeError):
    """Raised when a detection run is requested while another run is active."""


def register_available_models(settings: Settings, store: MetadataStore) -> int:
    """Scan `models_dir` for `*.manifest.json` files and register verified metadata."""
    models_dir = settings.models_dir
    if not models_dir.is_dir():
        return 0
    registered = 0
    for manifest_path in sorted(models_dir.glob("*.manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            required = {
                "model_id",
                "model_version",
                "display_name",
                "algorithm",
                "feature_version",
                "feature_list_sha256",
                "n_numeric_features",
                "n_categorical_features",
                "n_total_features",
                "oof_score_col",
                "artifact_filename",
                "artifact_sha256",
            }
            if not required.issubset(manifest.keys()):
                missing = sorted(required - manifest.keys())
                raise ModelRegistrationError(
                    f"Manifest {manifest_path.name} missing required fields: {missing}"
                )
            store.upsert_model(manifest)
            registered += 1
        except Exception as exc:
            logger.warning(
                "Skipping invalid model manifest",
                extra={"extra_fields": {"manifest": manifest_path.name, "error": str(exc)}},
            )
    return registered


def validate_feature_compatibility(df: pd.DataFrame, bundle: dict) -> list[str]:
    """Verify exact feature column availability and absence of leaky/target columns."""
    ordered_cols: list[str] = list(bundle["ordered_cols"])
    assert_no_leaky_columns(ordered_cols)
    if "is_mule" in ordered_cols:
        raise ModelRegistrationError("Model bundle illegally lists 'is_mule' as an input.")
    missing = [c for c in ordered_cols if c not in df.columns]
    if missing:
        raise ModelRegistrationError(
            f"Feature table missing {len(missing)} required columns: {missing[:5]}"
        )
    return ordered_cols


class InferenceService:
    """Coordinates single-concurrency inference-only detection runs."""

    def __init__(
        self,
        settings: Settings,
        store: MetadataStore,
        duck: DuckDataService,
    ) -> None:
        self.settings = settings
        self.store = store
        self.duck = duck
        self._lock = threading.Lock()

    def _artifact_path(self, manifest: dict) -> Path:
        filename = Path(str(manifest["artifact_filename"])).name
        path = (self.settings.models_dir / filename).resolve()
        if path.parent != self.settings.models_dir.resolve():
            raise ModelRegistrationError("Invalid artifact path outside models directory.")
        if not path.is_file():
            raise FileNotFoundError(
                f"Frozen model artifact '{filename}' is missing for model '{manifest['model_id']}'."
            )
        return path

    def load_model_bundle(self, model_record: dict) -> dict:
        art_path = self._artifact_path(model_record["manifest"])
        bundle = joblib.load(art_path)
        for key in ("preprocessor", "model", "ordered_cols", "model_id", "feature_version"):
            if key not in bundle:
                raise ModelRegistrationError(
                    f"Model artifact for '{model_record['model_id']}' missing key '{key}'."
                )
        if bundle["model_id"] != model_record["model_id"]:
            raise ModelRegistrationError("Artifact model_id does not match registered manifest.")
        return bundle

    def start_run(
        self,
        model_id: str,
        dataset_id: str,
        run_async: bool = True,
    ) -> dict:
        dataset = self.store.get_dataset(dataset_id)
        if dataset is None:
            raise KeyError(f"Dataset '{dataset_id}' is not registered.")
        model_rec = self.store.get_model(model_id)
        if model_rec is None:
            raise KeyError(f"Model '{model_id}' is not registered.")
        # Fail fast if artifact file is missing before creating a run record.
        self._artifact_path(model_rec["manifest"])
        if not self.settings.oof_csv.is_file():
            raise FileNotFoundError("Out-of-fold score file (nfpc_baseline_oof.csv) is missing.")

        with self._lock:
            if self.store.get_active_run() is not None:
                raise RunConflictError("Another detection run is already in progress.")

            run_id = f"run_{uuid.uuid4().hex[:12]}"
            started_at = utc_now_iso()
            fingerprint = str(dataset.get("sha256_features") or "")[:16]
            record = {
                "run_id": run_id,
                "dataset_id": dataset_id,
                "model_id": model_id,
                "model_version": model_rec["model_version"],
                "feature_version": model_rec["feature_version"],
                "dataset_sha256": fingerprint,
                "status": "queued",
                "progress_pct": 0,
                "total_accounts": 0,
                "train_oof_count": 0,
                "test_scored_count": 0,
                "zero_tx_count": 0,
                "snapshot_filename": None,
                "error_message": None,
                "started_at": started_at,
                "completed_at": None,
            }
            self.store.create_run(record)

        if run_async:
            worker = threading.Thread(
                target=self._execute_run,
                args=(run_id, model_rec, dataset),
                daemon=True,
                name=f"muleguard-{run_id}",
            )
            worker.start()
        else:
            self._execute_run(run_id, model_rec, dataset)
        return self.store.get_run(run_id) or record

    def _execute_run(self, run_id: str, model_rec: dict, dataset: dict) -> None:
        try:
            self.store.update_run(run_id, status="running", progress_pct=15)
            bundle = self.load_model_bundle(model_rec)
            manifest = model_rec["manifest"]
            oof_col = str(manifest["oof_score_col"])

            self.store.update_run(run_id, progress_pct=35)
            feats_df = self.duck.load_feature_matrix()
            ordered_cols = validate_feature_compatibility(feats_df, bundle)
            train_ids, test_ids = self.duck.load_split_ids()

            # Read ONLY account_id + the model's matching OOF column (never is_mule!).
            oof_header = set(pd.read_csv(self.settings.oof_csv, nrows=0).columns)
            if oof_col not in oof_header or "account_id" not in oof_header:
                raise ModelRegistrationError(
                    f"OOF score column '{oof_col}' missing from OOF file."
                )
            oof_df = pd.read_csv(
                self.settings.oof_csv,
                usecols=["account_id", oof_col],
            )
            oof_map = dict(
                zip(
                    oof_df["account_id"].astype(str),
                    oof_df[oof_col].astype(float),
                    strict=False,
                )
            )

            self.store.update_run(run_id, progress_pct=60)
            pred_ts = utc_now_iso()
            fingerprint = str(dataset.get("sha256_features") or "")[:16]

            # Build train rows strictly from cv_oof (NEVER in-sample model predictions).
            acct_series = feats_df["account_id"].astype(str)
            is_train = acct_series.isin(train_ids)
            is_test = acct_series.isin(test_ids)
            if (is_train & is_test).any():
                raise ValueError("Train/test overlap detected during inference.")

            train_part = feats_df.loc[is_train, ["account_id", "has_tx"]].copy()
            missing_oof = int((~train_part["account_id"].astype(str).isin(oof_map)).sum())
            if missing_oof > 0:
                raise ValueError(
                    f"{missing_oof} training accounts are missing out-of-fold scores."
                )
            train_part["model_score"] = (
                train_part["account_id"].astype(str).map(oof_map).astype(float)
            )
            train_part["prediction_source"] = "cv_oof"
            train_part["split_role"] = "TRAINING / EVALUATION REFERENCE"

            # Score ONLY unlabelled test accounts with the frozen baseline model.
            test_mask_df = feats_df.loc[is_test].copy()
            test_scores = np.zeros(0, dtype=float)
            if not test_mask_df.empty:
                x_te = bundle["preprocessor"].transform(test_mask_df[ordered_cols]).astype(
                    np.float32
                )
                test_scores = bundle["model"].predict_proba(x_te)[:, 1].astype(float)

            test_part = test_mask_df[["account_id", "has_tx"]].copy()
            test_part["model_score"] = test_scores
            test_part["prediction_source"] = "frozen_baseline_v1"
            test_part["split_role"] = "UNLABELLED TEST ACCOUNT"

            combined = pd.concat([train_part, test_part], ignore_index=True)
            if not np.isfinite(combined["model_score"].to_numpy(dtype=float)).all():
                raise ValueError("Non-finite prediction scores produced.")

            combined["has_tx"] = combined["has_tx"].astype(int).astype(bool)
            combined = combined.sort_values(
                ["model_score", "account_id"], ascending=[False, True], kind="mergesort"
            ).reset_index(drop=True)
            combined["rank"] = np.arange(1, len(combined) + 1, dtype=int)
            combined["model_version"] = str(model_rec["model_version"])
            combined["dataset_fingerprint"] = fingerprint
            combined["feature_version"] = str(model_rec["feature_version"])
            combined["prediction_timestamp"] = pred_ts
            combined["score_display_label"] = SCORE_DISPLAY_LABEL

            ordered_snap_cols = [
                "account_id",
                "model_version",
                "dataset_fingerprint",
                "feature_version",
                "prediction_source",
                "prediction_timestamp",
                "model_score",
                "score_display_label",
                "split_role",
                "has_tx",
                "rank",
            ]
            snap_name = f"{run_id}.parquet"
            snap_path = self.settings.runs_dir / snap_name
            self.duck.write_snapshot_parquet(combined[ordered_snap_cols], snap_path)

            self.store.update_run(
                run_id,
                status="completed",
                progress_pct=100,
                total_accounts=int(len(combined)),
                train_oof_count=int(len(train_part)),
                test_scored_count=int(len(test_part)),
                zero_tx_count=int((~combined["has_tx"]).sum()),
                snapshot_filename=snap_name,
                completed_at=utc_now_iso(),
            )
            logger.info(
                "Detection run completed",
                extra={
                    "extra_fields": {
                        "run_id": run_id,
                        "model_id": model_rec["model_id"],
                        "total_accounts": int(len(combined)),
                        "train_oof_count": int(len(train_part)),
                        "test_scored_count": int(len(test_part)),
                    }
                },
            )
        except Exception as exc:
            logger.exception(
                "Detection run failed",
                extra={"extra_fields": {"run_id": run_id, "error": str(exc)}},
            )
            self.store.update_run(
                run_id,
                status="failed",
                progress_pct=100,
                error_message=str(exc),
                completed_at=utc_now_iso(),
            )
