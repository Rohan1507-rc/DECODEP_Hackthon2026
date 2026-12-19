"""Reproducible customer-grouped 5-fold baseline benchmark on real NFPC Phase 1 data.

Evaluates:
- DummyClassifier (stratified)
- LogisticRegression (balanced, standardized numeric + one-hot categorical)
- HistGradientBoostingClassifier (class-weighted, early_stopping=False, full 114 features)
- HistGradientBoostingClassifier (balance-ablated diagnostic dropping 6 undated balance cols)

Strict leakage discipline:
- Reads pre-built `account_features.parquet` from `D:\\MULEGUARD_DATA\\nfpc\\features\\`.
- Verifies `assert_no_leaky_columns()` and keeps `is_mule` strictly as target.
- Uses `customer_grouped_folds()` (`StratifiedGroupKFold`, 5 folds, `seed=42`) so the
  50 multi-account customers never straddle train and validation folds.
- Fits imputers, scalers, encoders, and models strictly inside each training fold.
- Uses fixed threshold `0.50` (never tuned on validation fold) plus threshold-free
  ranking metrics (`ROC-AUC`, `PR-AUC`, `Recall@1%`, `Recall@5%`, `Precision@1%`,
  `Precision@5%`).
- Note: NFPC Phase 1 `train_labels.csv` does not provide `suspicious_start` or
  `suspicious_end` ground-truth intervals, so temporal IoU is NOT computed or fabricated.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from aml.nfpc_data import (  # noqa: E402
    assert_no_leaky_columns,
    customer_grouped_folds,
    load_nfpc_split_frames,
    open_duckdb,
    register_nfpc_views,
)
from aml.nfpc_features import NFPC_CATEGORICAL_COLS, NFPC_ID_COLS  # noqa: E402

RAW_DIR = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\EDA-Phase-1"
)
WORK_DIR = Path(r"D:\MULEGUARD_DATA\nfpc")
TX_PQ = WORK_DIR / "parquet" / "transactions.parquet"
FEAT_PQ = WORK_DIR / "features" / "account_features.parquet"
MODELS_DIR = WORK_DIR / "models"
OUT_JSON = MODELS_DIR / "nfpc_baseline_results.json"
OUT_OOF = MODELS_DIR / "nfpc_baseline_oof.csv"

SEED = 42
N_SPLITS = 5
FIXED_THRESHOLD = 0.50

BALANCE_COLS = (
    "avg_balance",
    "monthly_avg_balance",
    "quarterly_avg_balance",
    "daily_avg_balance",
    "has_neg_balance",
    "avg_bal_missing",
)

HGB_PARAMS = dict(
    max_leaf_nodes=31,
    learning_rate=0.05,
    max_iter=300,
    min_samples_leaf=30,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED,
)

LOGREG_PARAMS = dict(
    C=0.5,
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs",
    random_state=SEED,
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_rss_mb() -> float:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wt.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wt.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return -1.0
    return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _budget_metrics(y_true: np.ndarray, scores: np.ndarray, frac: float) -> tuple[float, float]:
    k = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-scores, kind="mergesort")[:k]
    tp = int(y_true[order].sum())
    pos = max(int(y_true.sum()), 1)
    return tp / pos, tp / k


def _eval_fold(y_true: np.ndarray, scores: np.ndarray, threshold: float = FIXED_THRESHOLD) -> dict:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    r1, p1 = _budget_metrics(y_true, scores, 0.01)
    r5, p5 = _budget_metrics(y_true, scores, 0.05)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "recall_at_1pct": float(r1),
        "precision_at_1pct": float(p1),
        "recall_at_5pct": float(r5),
        "precision_at_5pct": float(p5),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _aggregate_folds(fold_metrics: list[dict]) -> dict:
    keys = [
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "recall_at_1pct",
        "precision_at_1pct",
        "recall_at_5pct",
        "precision_at_5pct",
    ]
    out: dict = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    out["confusion_sum"] = {
        c: int(sum(m[c] for m in fold_metrics)) for c in ("tn", "fp", "fn", "tp")
    }
    return out


def _make_logreg_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(**LOGREG_PARAMS))])


def _make_hgb_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    # HistGradientBoostingClassifier handles NaN natively on numeric features.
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


def _class_weights(y: np.ndarray) -> np.ndarray:
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    return np.where(y == 1, neg / pos, 1.0)


def main() -> None:
    t_total = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    con = open_duckdb(memory_limit="1GB", threads=2, temp_directory=WORK_DIR / "duckdb_tmp")
    try:
        register_nfpc_views(con, RAW_DIR, tx_parquet=TX_PQ, expected_shards=6)
        feats_df = con.execute(
            f"SELECT * FROM read_parquet('{FEAT_PQ.as_posix()}') ORDER BY account_id"
        ).df()
        train_targets, test_accounts, linkage = load_nfpc_split_frames(con)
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

    y = train_df["is_mule"].to_numpy(dtype=int)
    folds = customer_grouped_folds(train_targets, linkage, n_splits=N_SPLITS, seed=SEED)

    feature_cols_all = [c for c in feats_df.columns if c not in NFPC_ID_COLS]
    cat_cols_all = [c for c in feature_cols_all if c in NFPC_CATEGORICAL_COLS]
    num_cols_all = [c for c in feature_cols_all if c not in NFPC_CATEGORICAL_COLS]

    num_cols_nobal = [c for c in num_cols_all if c not in BALANCE_COLS]
    cat_cols_nobal = list(cat_cols_all)

    oof = pd.DataFrame({
        "account_id": train_df["account_id"],
        "is_mule": y,
        "fold": -1,
    })

    experiments: dict[str, dict] = {}
    configs = [
        ("dummy_stratified", "dummy", num_cols_all, cat_cols_all),
        ("logreg_all_114", "logreg", num_cols_all, cat_cols_all),
        ("hgb_all_114", "hgb", num_cols_all, cat_cols_all),
        ("hgb_no_balances_108", "hgb", num_cols_nobal, cat_cols_nobal),
    ]

    for name, kind, ncols, ccols in configs:
        t0 = time.perf_counter()
        fold_metrics = []
        oof_scores = np.zeros(len(train_df), dtype=np.float64)
        cat_indices = list(range(len(ncols), len(ncols) + len(ccols)))

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            x_tr = train_df.iloc[tr_idx][ncols + ccols]
            y_tr = y[tr_idx]
            x_va = train_df.iloc[va_idx][ncols + ccols]
            y_va = y[va_idx]

            if kind == "dummy":
                model = DummyClassifier(strategy="stratified", random_state=SEED + fold_idx)
                model.fit(np.zeros((len(y_tr), 1)), y_tr)
                va_scores = model.predict_proba(np.zeros((len(y_va), 1)))[:, 1]
            elif kind == "logreg":
                pipe = _make_logreg_pipeline(ncols, ccols)
                pipe.fit(x_tr, y_tr)
                va_scores = pipe.predict_proba(x_va)[:, 1]
            elif kind == "hgb":
                pre = _make_hgb_preprocessor(ncols, ccols)
                x_tr_t = pre.fit_transform(x_tr).astype(np.float32)
                x_va_t = pre.transform(x_va).astype(np.float32)
                cfg = {**HGB_PARAMS, "categorical_features": cat_indices}
                clf = HistGradientBoostingClassifier(**cfg)
                clf.fit(x_tr_t, y_tr, sample_weight=_class_weights(y_tr))
                va_scores = clf.predict_proba(x_va_t)[:, 1]
            else:
                raise ValueError(f"Unknown model kind: {kind}")

            oof_scores[va_idx] = va_scores
            oof.loc[va_idx, "fold"] = fold_idx
            m = _eval_fold(y_va, va_scores, threshold=FIXED_THRESHOLD)
            m["fold"] = fold_idx
            m["valid_n"] = int(len(va_idx))
            m["valid_pos"] = int(y_va.sum())
            fold_metrics.append(m)

        oof[f"score_{name}"] = oof_scores
        agg = _aggregate_folds(fold_metrics)
        oof_roc = float(roc_auc_score(y, oof_scores))
        oof_pr = float(average_precision_score(y, oof_scores))

        experiments[name] = {
            "kind": kind,
            "n_numeric_features": len(ncols),
            "n_categorical_features": len(ccols),
            "n_total_features": len(ncols) + len(ccols),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "per_fold": fold_metrics,
            "aggregate_mean_std": agg,
            "pooled_oof_roc_auc": round(oof_roc, 4),
            "pooled_oof_pr_auc": round(oof_pr, 4),
        }

    # Feature importance check via permutation on fold 0? Keep fast & deterministic:
    # simply run fold-0 sanity importances via gain-free diff omitted; record exact cols instead.
    results = {
        "dataset": "NFPC Phase 1 (real banking data, single currency INR)",
        "hashes": {
            "transactions_parquet_sha256": _sha256_file(TX_PQ),
            "account_features_parquet_sha256": _sha256_file(FEAT_PQ),
            "train_labels_csv_sha256": _sha256_file(RAW_DIR / "train_labels.csv"),
            "test_accounts_csv_sha256": _sha256_file(RAW_DIR / "test_accounts.csv"),
        },
        "protocol": {
            "cv": "StratifiedGroupKFold",
            "group_col": "customer_id",
            "n_splits": N_SPLITS,
            "seed": SEED,
            "fixed_threshold": FIXED_THRESHOLD,
            "train_accounts": int(len(train_df)),
            "train_positives": int(y.sum()),
            "train_prevalence_pct": round(100.0 * float(y.mean()), 4),
            "test_accounts": int(len(test_accounts)),
            "temporal_iou": "UNAVAILABLE (train_labels.csv has no suspicious_start/suspicious_end)",
        },
        "model_configs": {
            "dummy_stratified": {"strategy": "stratified", "random_state": "SEED + fold"},
            "logreg_all_114": LOGREG_PARAMS,
            "hgb_all_114": HGB_PARAMS,
            "hgb_no_balances_108": {**HGB_PARAMS, "dropped_cols": list(BALANCE_COLS)},
        },
        "feature_cols_all": {
            "numeric": num_cols_all,
            "categorical": cat_cols_all,
        },
        "experiments": experiments,
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    oof.to_csv(OUT_OOF, index=False)
    print(f"DONE in {results['total_elapsed_s']}s | peak_rss_mb={results['peak_rss_mb']}")
    for name, exp in experiments.items():
        agg = exp["aggregate_mean_std"]
        print(
            f"{name:22s} | ROC-AUC={agg['roc_auc']['mean']:.4f}±{agg['roc_auc']['std']:.4f} "
            f"| PR-AUC={agg['pr_auc']['mean']:.4f}±{agg['pr_auc']['std']:.4f} "
            f"| F1={agg['f1']['mean']:.4f} | R@1%={agg['recall_at_1pct']['mean']:.4f} "
            f"| R@5%={agg['recall_at_5pct']['mean']:.4f} | {exp['elapsed_s']}s"
        )
    print(f"Saved: {OUT_JSON} and {OUT_OOF}")


if __name__ == "__main__":
    main()
