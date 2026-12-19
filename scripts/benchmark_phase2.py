"""Controlled Phase 2 benchmark: P0.5 baseline (14 cols) vs Phase 2 (28 cols) & ablations.

All experiments share identical datasets, whole-timestamp chronological splits,
model hyperparameters, and validation-only calibration/threshold selection.
Results are strictly from synthetic data and must never be claimed as real-world
banking performance.

    python scripts/benchmark_phase2.py
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aml import aml_data, behaviour_features, graph_features, metrics, model  # noqa: E402

SEEDS = [7, 42, 99]

GROUPS: dict[str, list[str]] = {
    "velocity_balance": [
        "src_out_burst_1d",
        "dst_in_burst_1d",
        "src_out_velocity_ratio",
        "dst_in_velocity_ratio",
        "dst_in_out_balance_shift",
    ],
    "dormancy": [
        "src_hours_since_prev_log",
        "dst_hours_since_prev_log",
        "src_post_dormancy_burst_1d",
    ],
    "mad_z": [
        "dst_amt_log_mad_z",
        "src_amt_log_mad_z",
    ],
    "unique_cp": [
        "dst_in_unique_senders_3d",
        "src_out_unique_rcvr_3d",
    ],
    "cross_boundary": [
        "is_cross_currency",
        "is_cross_bank",
    ],
}


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _rss_mb() -> tuple[float, float]:
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def _best_f1_threshold(y_valid: np.ndarray, scores_valid: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_valid, scores_valid)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    idx = int(np.argmax(f1[:-1])) if len(thr) > 0 else 0
    return float(thr[idx]) if len(thr) > 0 else 0.5


def _eval_experiment(
    name: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    cohorts: dict[str, np.ndarray],
) -> tuple[dict, pd.DataFrame]:
    t0 = time.perf_counter()
    clf = model.train_model(train_df, feature_cols)
    va_raw = model.score(clf, valid_df, feature_cols)
    te_raw = model.score(clf, test_df, feature_cols)
    cal = model.fit_platt_calibrator(va_raw, valid_df["is_laundering"].to_numpy())
    te_cal = model.calibrate_scores(cal, te_raw)
    elapsed = time.perf_counter() - t0

    y_va = valid_df["is_laundering"].to_numpy()
    y_te = test_df["is_laundering"].to_numpy()

    thr = _best_f1_threshold(y_va, va_raw)
    pred = (te_raw >= thr).astype(int)
    tp = int(((pred == 1) & (y_te == 1)).sum())
    fp = int(((pred == 1) & (y_te == 0)).sum())
    fn = int(((pred == 0) & (y_te == 1)).sum())
    tn = int(((pred == 0) & (y_te == 0)).sum())

    b1 = metrics.at_budget(test_df, te_raw, max(1, int(0.01 * len(test_df))))
    b5 = metrics.at_budget(test_df, te_raw, max(1, int(0.05 * len(test_df))))
    typ = metrics.per_typology_recall(test_df, te_raw, max(1, int(0.02 * len(test_df))))

    row = {
        "experiment": name,
        "n_features": len(feature_cols),
        "pr_auc": metrics.pr_auc(y_te, te_raw),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "fpr": fp / max(fp + tn, 1),
        "brier_raw": metrics.brier_score(y_te, te_raw),
        "brier_cal": metrics.brier_score(y_te, te_cal),
        "recall_at_1pct": b1["recall"],
        "recall_at_5pct": b5["recall"],
        "hub_fpr": float(pred[cohorts["legit_hub"]].mean()) if cohorts["legit_hub"].any() else 0.0,
        "dorm_legit_fpr": (
            float(pred[cohorts["dorm_legit"]].mean()) if cohorts["dorm_legit"].any() else 0.0
        ),
        "dorm_mule_rec": (
            float(pred[cohorts["dorm_mule"]].mean()) if cohorts["dorm_mule"].any() else 0.0
        ),
        "accel_mule_rec": (
            float(pred[cohorts["accel_mule"]].mean()) if cohorts["accel_mule"].any() else 0.0
        ),
        "train_eval_s": elapsed,
    }
    return row, typ


def _build_cohorts(full_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Identify evaluation cohorts for FPR/recall breakdown (never used as features)."""
    deg = pd.concat([full_df["from_account"], full_df["to_account"]]).value_counts()
    hub_accts = set(deg[deg >= 150].index)
    # Dormancy gap >= 14D on prior timestamp history in test_df.
    dorm_gap = test_df["src_hours_since_prev_log"].to_numpy() >= np.log1p(14 * 24.0)
    post_dorm = test_df["src_post_dormancy_burst_1d"].to_numpy() >= 1.0
    is_dorm_ev = dorm_gap | post_dorm
    y_te = test_df["is_laundering"].to_numpy()
    is_hub = (
        (test_df["from_account"].isin(hub_accts) | test_df["to_account"].isin(hub_accts))
        & (y_te == 0)
    ).to_numpy()
    return {
        "legit_hub": is_hub,
        "dorm_legit": is_dorm_ev & (y_te == 0),
        "dorm_mule": is_dorm_ev & (y_te == 1),
        "accel_mule": (test_df["src_out_velocity_ratio"].to_numpy() >= 3.0) & (y_te == 1),
    }


def main() -> None:
    base_cols = list(graph_features.FEATURE_COLS)
    beh_cols = list(behaviour_features.BEHAVIOUR_FEATURE_COLS)
    all_rows = []
    typ_rows = []

    print(f"Benchmarking seeds {SEEDS} on realistic_mock_aml_frames() ...\n")
    for seed in SEEDS:
        r_start, _ = _rss_mb()
        raw = aml_data.realistic_mock_aml_frames(seed=seed)
        df = aml_data.load_aml_frame(raw)
        del raw

        t_p0 = time.perf_counter()
        pf, pcols = graph_features.prior_features(df)
        dt_p0 = time.perf_counter() - t_p0

        t_b0 = time.perf_counter()
        bf, bcols = behaviour_features.behavioural_features(df)
        dt_b = time.perf_counter() - t_b0

        combined = pd.concat([pf, bf[bcols]], axis=1)
        del df, pf, bf
        _, r_peak = _rss_mb()

        train_df, valid_df, test_df = model.time_split(combined)
        cohorts = _build_cohorts(combined, test_df)

        print(
            f"[seed={seed}] rows={len(combined):,} (tr={len(train_df):,}, va={len(valid_df):,}, "
            f"te={len(test_df):,}) prev={combined['is_laundering'].mean():.3%} "
            f"prior_s={dt_p0:.2f}s beh_s={dt_b:.2f}s rss_start={r_start:.0f}MB peak={r_peak:.0f}MB"
        )
        print(
            f"  cohorts in test: legit_hub={cohorts['legit_hub'].sum():,}, "
            f"dorm_legit={cohorts['dorm_legit'].sum():,}, "
            f"dorm_mule={cohorts['dorm_mule'].sum():,}, "
            f"accel_mule={cohorts['accel_mule'].sum():,}"
        )

        configs: list[tuple[str, list[str]]] = [
            ("A_p05_baseline", base_cols),
            ("B_phase2_all", base_cols + beh_cols),
            *[
                (f"C_p05+{gname}", base_cols + gcols)
                for gname, gcols in GROUPS.items()
            ],
        ]

        # Optional IsolationForest ablation: fit strictly on train_df (never valid/test).
        iso_cols = base_cols + beh_cols
        iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1)
        iso.fit(train_df[iso_cols].to_numpy(np.float32))
        train_df = train_df.copy()
        valid_df = valid_df.copy()
        test_df = test_df.copy()
        train_df["iso_anomaly"] = -iso.decision_function(train_df[iso_cols].to_numpy(np.float32))
        valid_df["iso_anomaly"] = -iso.decision_function(valid_df[iso_cols].to_numpy(np.float32))
        test_df["iso_anomaly"] = -iso.decision_function(test_df[iso_cols].to_numpy(np.float32))
        configs.append(("C_phase2+iso_forest", base_cols + beh_cols + ["iso_anomaly"]))

        for exp_name, fcols in configs:
            row, typ = _eval_experiment(exp_name, train_df, valid_df, test_df, fcols, cohorts)
            row["seed"] = seed
            all_rows.append(row)
            if not typ.empty and exp_name in ("A_p05_baseline", "B_phase2_all"):
                typ = typ.copy()
                typ["experiment"] = exp_name
                typ["seed"] = seed
                typ_rows.append(typ)

    res = pd.DataFrame(all_rows)
    agg_cols = [
        "n_features", "pr_auc", "precision", "recall", "f1", "fpr",
        "brier_raw", "brier_cal", "recall_at_1pct", "recall_at_5pct",
        "hub_fpr", "dorm_legit_fpr", "dorm_mule_rec", "accel_mule_rec", "train_eval_s",
    ]
    mean_df = res.groupby("experiment", sort=False)[agg_cols].mean()
    print("\n=== MEAN ACROSS SEEDS ===")
    with pd.option_context("display.max_columns", 20, "display.width", 220):
        print(mean_df.round(4).to_string())

    if typ_rows:
        tdf = pd.concat(typ_rows, ignore_index=True)
        tmean = tdf.groupby(["experiment", "pattern"])["recall"].mean().unstack("experiment")
        print("\n=== PER-TYPOLOGY RECALL @ 2% BUDGET (MEAN ACROSS SEEDS) ===")
        print(tmean.round(4).to_string())


if __name__ == "__main__":
    main()
