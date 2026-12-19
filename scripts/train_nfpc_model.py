"""Offline training and artifact registration for approved NFPC baseline models.

Freezes:
- `hgb_all_114_v1` (99 numeric + 15 categorical = 114 features)
- `hgb_no_balances_108_v1` (93 numeric + 15 categorical = 108 features; no undated balance cols)

Strict anti-leakage rules:
- Fits preprocessors and classifiers strictly on labelled `train_targets` accounts.
  Unlabelled `test_accounts` are never touched during fitting.
- Never uses `is_mule` or quarantined leaky columns (`freeze_date`, `unfreeze_date`,
  `account_status`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`) as inputs.
- Verifies dataset SHA-256 hashes match the recorded baseline benchmark before freezing.
- Dashboard detection runs load these frozen `.joblib` artifacts for inference ONLY —
  never silently retraining during runtime.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from aml.nfpc_data import (  # noqa: E402
    assert_no_leaky_columns,
    load_nfpc_split_frames,
    open_duckdb,
    register_nfpc_views,
)
from aml.nfpc_features import NFPC_CATEGORICAL_COLS, NFPC_ID_COLS  # noqa: E402

DEFAULT_RAW_DIR = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\EDA-Phase-1"
)
DEFAULT_WORK_DIR = Path(r"D:\MULEGUARD_DATA\nfpc")

SEED = 42
FEATURE_VERSION = "nfpc_duckdb_v1"
SCORE_DISPLAY_LABEL = "MODEL SCORE (UNCALIBRATED)"

BALANCE_COLS: tuple[str, ...] = (
    "avg_balance",
    "monthly_avg_balance",
    "quarterly_avg_balance",
    "daily_avg_balance",
    "has_neg_balance",
    "avg_bal_missing",
)

HGB_PARAMS: dict = {
    "max_leaf_nodes": 31,
    "learning_rate": 0.05,
    "max_iter": 300,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": SEED,
}

MODEL_SPECS: tuple[dict, ...] = (
    {
        "model_id": "hgb_all_114_v1",
        "model_version": "1.0.0",
        "display_name": "HGB Baseline (All 114 Features)",
        "experiment_key": "hgb_all_114",
        "oof_score_col": "score_hgb_all_114",
        "dropped_cols": (),
        "is_default": True,
        "notes": "Primary approved NFPC baseline (5-fold customer-grouped CV).",
    },
    {
        "model_id": "hgb_no_balances_108_v1",
        "model_version": "1.0.0",
        "display_name": "HGB Baseline (108 Features, No Balances)",
        "experiment_key": "hgb_no_balances_108",
        "oof_score_col": "score_hgb_no_balances_108",
        "dropped_cols": BALANCE_COLS,
        "is_default": False,
        "notes": "Ablation excluding 6 undated account balance snapshot columns.",
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_list(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def make_hgb_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                    (
                        "ord",
                        OrdinalEncoder(
                            handle_unknown="use_encoded_value",
                            unknown_value=-1,
                            dtype=np.float32,
                        ),
                    ),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def class_weights(y: np.ndarray) -> np.ndarray:
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    return np.where(y == 1, neg / pos, 1.0)


def fit_and_save_model(
    train_df: pd.DataFrame,
    spec: dict,
    models_dir: Path,
    dataset_hashes: dict[str, str],
    cv_metrics: dict | None = None,
    feature_version: str = FEATURE_VERSION,
    hgb_params: dict | None = None,
) -> tuple[Path, Path]:
    """Fit one approved baseline spec on `train_df` only and persist artifact + manifest."""
    if "is_mule" not in train_df.columns:
        raise ValueError("train_df must contain target column 'is_mule'.")

    excluded = set(NFPC_ID_COLS) | {"is_mule"} | set(spec["dropped_cols"])
    feature_cols = [c for c in train_df.columns if c not in excluded]
    assert_no_leaky_columns(feature_cols)

    cat_cols = [c for c in feature_cols if c in NFPC_CATEGORICAL_COLS]
    num_cols = [c for c in feature_cols if c not in NFPC_CATEGORICAL_COLS]
    if not num_cols and not cat_cols:
        raise ValueError(f"No feature columns remaining for spec {spec['model_id']}.")

    params = dict(HGB_PARAMS if hgb_params is None else hgb_params)
    ordered_cols = num_cols + cat_cols
    cat_indices = list(range(len(num_cols), len(ordered_cols)))

    pre = make_hgb_preprocessor(num_cols, cat_cols)
    x_tr = pre.fit_transform(train_df[ordered_cols]).astype(np.float32)
    y_tr = train_df["is_mule"].to_numpy(dtype=int)
    if len(np.unique(y_tr)) < 2:
        raise ValueError("Training data must contain both classes (0 and 1).")

    clf = HistGradientBoostingClassifier(**{**params, "categorical_features": cat_indices})
    clf.fit(x_tr, y_tr, sample_weight=class_weights(y_tr))

    models_dir.mkdir(parents=True, exist_ok=True)
    model_id = spec["model_id"]
    artifact_path = models_dir / f"{model_id}.joblib"
    manifest_path = models_dir / f"{model_id}.manifest.json"

    bundle = {
        "model_id": model_id,
        "model_version": spec["model_version"],
        "feature_version": feature_version,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "ordered_cols": ordered_cols,
        "preprocessor": pre,
        "model": clf,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    joblib.dump(bundle, artifact_path, compress=3)

    manifest = {
        "model_id": model_id,
        "model_version": spec["model_version"],
        "display_name": spec["display_name"],
        "algorithm": "HistGradientBoostingClassifier",
        "feature_version": feature_version,
        "feature_list_sha256": sha256_list(ordered_cols),
        "n_numeric_features": len(num_cols),
        "n_categorical_features": len(cat_cols),
        "n_total_features": len(ordered_cols),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "dropped_cols": list(spec["dropped_cols"]),
        "oof_score_col": spec["oof_score_col"],
        "is_default": bool(spec["is_default"]),
        "hyperparameters": params,
        "class_weighting": "balanced_neg_over_pos",
        "score_display_label": SCORE_DISPLAY_LABEL,
        "calibration_status": "uncalibrated",
        "calibration_warning": (
            "Scores are uncalibrated ranking outputs from a class-weighted model, "
            "NOT probabilities of criminal activity."
        ),
        "dataset_hashes": dataset_hashes,
        "artifact_filename": artifact_path.name,
        "artifact_sha256": sha256_file(artifact_path),
        "train_account_count": int(len(train_df)),
        "train_positive_count": int(y_tr.sum()),
        "trained_at": bundle["trained_at"],
        "cv_metrics": cv_metrics,
        "notes": spec["notes"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifact_path, manifest_path


def freeze_nfpc_models(
    raw_dir: Path = DEFAULT_RAW_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    verify_baseline_hashes: bool = True,
) -> list[dict]:
    tx_pq = work_dir / "parquet" / "transactions.parquet"
    feat_pq = work_dir / "features" / "account_features.parquet"
    models_dir = work_dir / "models"
    baseline_json = models_dir / "nfpc_baseline_results.json"
    oof_csv = models_dir / "nfpc_baseline_oof.csv"

    for p in (tx_pq, feat_pq, oof_csv):
        if not p.is_file():
            raise FileNotFoundError(f"Required input missing: '{p}'.")

    dataset_hashes = {
        "transactions_parquet_sha256": sha256_file(tx_pq),
        "account_features_parquet_sha256": sha256_file(feat_pq),
        "train_labels_csv_sha256": sha256_file(raw_dir / "train_labels.csv"),
        "test_accounts_csv_sha256": sha256_file(raw_dir / "test_accounts.csv"),
    }

    baseline_data: dict = {}
    if baseline_json.is_file():
        baseline_data = json.loads(baseline_json.read_text(encoding="utf-8"))
        if verify_baseline_hashes:
            recorded = baseline_data.get("hashes", {})
            for key, val in dataset_hashes.items():
                if key in recorded and recorded[key] != val:
                    raise RuntimeError(
                        f"Hash mismatch for {key}: recorded {recorded[key]} != actual {val}."
                    )

    con = open_duckdb(memory_limit="1GB", threads=2, temp_directory=work_dir / "duckdb_tmp")
    try:
        register_nfpc_views(con, raw_dir, tx_parquet=tx_pq)
        feats_df = con.execute(
            f"SELECT * FROM read_parquet('{feat_pq.as_posix()}') ORDER BY account_id"
        ).df()
        train_targets, _test_accounts, _linkage = load_nfpc_split_frames(con)
    finally:
        con.close()

    assert_no_leaky_columns(feats_df.columns)
    assert "is_mule" not in feats_df.columns

    train_df = (
        train_targets.merge(feats_df, on="account_id", how="inner")
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    if len(train_df) != len(train_targets):
        raise RuntimeError("Feature join dropped training accounts.")

    oof_cols = set(pd.read_csv(oof_csv, nrows=0).columns)
    written: list[dict] = []
    for spec in MODEL_SPECS:
        if spec["oof_score_col"] not in oof_cols:
            raise ValueError(
                f"Expected OOF column '{spec['oof_score_col']}' missing from {oof_csv.name}."
            )
        exp = baseline_data.get("experiments", {}).get(spec["experiment_key"], {})
        cv_metrics = {
            "aggregate_mean_std": exp.get("aggregate_mean_std"),
            "pooled_oof_roc_auc": exp.get("pooled_oof_roc_auc"),
            "pooled_oof_pr_auc": exp.get("pooled_oof_pr_auc"),
            "protocol": baseline_data.get("protocol"),
        } if exp else None

        art_path, man_path = fit_and_save_model(
            train_df=train_df,
            spec=spec,
            models_dir=models_dir,
            dataset_hashes=dataset_hashes,
            cv_metrics=cv_metrics,
        )
        written.append({
            "model_id": spec["model_id"],
            "artifact_mb": round(art_path.stat().st_size / (1024 * 1024), 3),
            "manifest_file": man_path.name,
        })
    return written


def main() -> None:
    written = freeze_nfpc_models()
    print(json.dumps({"status": "ok", "models": written}, indent=2))


if __name__ == "__main__":
    main()
