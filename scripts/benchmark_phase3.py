"""Controlled Phase 3 benchmark: P0.5 vs Phase 2 vs Phase 3 & peer-group ablations.

All configurations share identical synthetic datasets, rows, labels, whole-timestamp
chronological splits, model hyperparameters (`early_stopping=False`), validation-only
Platt calibration, and validation-only F1 threshold selection.

Peer features use strictly causal prequential expanding-window snapshots inside
`train_df` (`build_train_peer_features()`) and a frozen training-only `PeerBaseline`
for `valid_df` and `test_df` (`transform_peer_features()`).

Results are strictly SYNTHETIC and must never be claimed as real-world banking
performance.

    python scripts/benchmark_phase3.py
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aml import aml_data, behaviour_features, graph_features, metrics, model, peer_features  # noqa: E402

SEEDS = [7, 42, 99]
OUT_JSON = Path(__file__).resolve().parents[3] / "docs" / "phase3_benchmark_results.json"

PEER_GROUPS: dict[str, list[str]] = {
    "burst_peer": ["src_burst_3d_peer_z", "dst_burst_3d_peer_z"],
    "velocity_peer": ["src_velocity_peer_z", "dst_velocity_peer_z"],
    "unique_cp_peer": ["src_unique_cp_3d_peer_z", "dst_unique_cp_3d_peer_z"],
    "monetary_peer": ["src_amt_currency_peer_z", "dst_amt_currency_peer_z"],
    "gap_peer": ["src_gap_peer_z"],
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


def _test_digest(df: pd.DataFrame) -> str:
    cols = ["ts", "from_account", "to_account", "amount", "payment_currency", "is_laundering"]
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _eval_fallback_counts(df: pd.DataFrame, baseline: peer_features.PeerBaseline) -> dict[str, int]:
    """Count how many rows in `df` used fallback/neutral cohorts on the frozen baseline."""
    data = peer_features._validate_and_prepare(df)
    _, fb = peer_features._transform_prepared(data, len(df), baseline)
    return fb


def _build_cohorts(full_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    deg = pd.concat([full_df["from_account"], full_df["to_account"]]).value_counts()
    hub_accts = set(deg[deg >= 150].index)
    dorm_gap = test_df["src_hours_since_prev_log"].to_numpy() >= np.log1p(14 * 24.0)
    post_dorm = test_df["src_post_dormancy_burst_1d"].to_numpy() >= 1.0
    is_dorm_ev = dorm_gap | post_dorm
    y_te = test_df["is_laundering"].to_numpy()
    is_hub = (
        (test_df["from_account"].isin(hub_accts) | test_df["to_account"].isin(hub_accts))
        & (y_te == 0)
    ).to_numpy()
    is_new = (test_df["src_out_cnt_prior"].to_numpy() == 0) & (y_te == 0)
    return {
        "legit_hub": is_hub,
        "dorm_legit": is_dorm_ev & (y_te == 0),
        "dorm_mule": is_dorm_ev & (y_te == 1),
        "new_acct_legit": is_new,
    }


def _typology_metrics(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    pred: np.ndarray,
) -> list[dict]:
    y = test_df["is_laundering"].to_numpy(int)
    pats = test_df["pattern"].astype(str).to_numpy()
    total_fp = int(((pred == 1) & (y == 0)).sum())
    budget2 = max(1, int(0.02 * len(test_df)))
    order = np.argsort(-scores, kind="mergesort")
    flagged2 = np.zeros(len(scores), dtype=bool)
    flagged2[order[:budget2]] = True

    rows = []
    for pat in sorted({p for p, yi in zip(pats, y, strict=True) if yi == 1 and p}):
        mask = (y == 1) & (pats == pat)
        support = int(mask.sum())
        tp_thr = int((mask & (pred == 1)).sum())
        tp_2pct = int((mask & flagged2).sum())
        rows.append({
            "pattern": pat,
            "support": support,
            "tp_thr": tp_thr,
            "recall_thr": tp_thr / max(support, 1),
            "recall_at_2pct": tp_2pct / max(support, 1),
            # False positives carry no typology label, so report TP/(TP+global_FP) explicitly.
            "tp_over_tp_plus_global_fp": tp_thr / max(tp_thr + total_fp, 1),
        })
    return rows


def _currency_metrics(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    pred: np.ndarray,
    min_pos: int = 15,
) -> list[dict]:
    y = test_df["is_laundering"].to_numpy(int)
    curs = test_df["payment_currency"].astype(str).str.strip().to_numpy()
    rows = []
    for cur in sorted(set(curs)):
        m = curs == cur
        yc = y[m]
        pos = int((yc == 1).sum())
        neg = int((yc == 0).sum())
        if pos < min_pos or neg == 0:
            continue
        sc = scores[m]
        pc = pred[m]
        tp = int(((pc == 1) & (yc == 1)).sum())
        fp = int(((pc == 1) & (yc == 0)).sum())
        rows.append({
            "currency": cur,
            "support": int(m.sum()),
            "positives": pos,
            "pr_auc": metrics.pr_auc(yc, sc),
            "roc_auc": float(roc_auc_score(yc, sc)),
            "f1": float(f1_score(yc, pc, zero_division=0)),
            "fpr": fp / max(neg, 1),
            "recall": tp / max(pos, 1),
        })
    return rows


def _eval_config(
    name: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    cohorts: dict[str, np.ndarray],
) -> tuple[dict, list[dict], list[dict]]:
    t0 = time.perf_counter()
    clf = model.train_model(train_df, feature_cols)
    assert clf.early_stopping is False, "Expected explicit early_stopping=False"
    va_raw = model.score(clf, valid_df, feature_cols)
    te_raw = model.score(clf, test_df, feature_cols)
    cal = model.fit_platt_calibrator(va_raw, valid_df["is_laundering"].to_numpy())
    te_cal = model.calibrate_scores(cal, te_raw)
    elapsed = time.perf_counter() - t0

    y_va = valid_df["is_laundering"].to_numpy(int)
    y_te = test_df["is_laundering"].to_numpy(int)
    thr = _best_f1_threshold(y_va, va_raw)
    pred = (te_raw >= thr).astype(int)

    tp = int(((pred == 1) & (y_te == 1)).sum())
    fp = int(((pred == 1) & (y_te == 0)).sum())
    fn = int(((pred == 0) & (y_te == 1)).sum())
    tn = int(((pred == 0) & (y_te == 0)).sum())

    b1 = metrics.at_budget(test_df, te_raw, max(1, int(0.01 * len(test_df))))
    b5 = metrics.at_budget(test_df, te_raw, max(1, int(0.05 * len(test_df))))

    row = {
        "experiment": name,
        "n_features": len(feature_cols),
        "threshold": thr,
        "pr_auc": metrics.pr_auc(y_te, te_raw),
        "roc_auc": float(roc_auc_score(y_te, te_raw)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "fpr": fp / max(fp + tn, 1),
        "brier_raw": metrics.brier_score(y_te, te_raw),
        "brier_cal": metrics.brier_score(y_te, te_cal),
        "recall_at_1pct": b1["recall"],
        "precision_at_1pct": b1["precision"],
        "recall_at_5pct": b5["recall"],
        "precision_at_5pct": b5["precision"],
        "hub_fpr": float(pred[cohorts["legit_hub"]].mean()) if cohorts["legit_hub"].any() else 0.0,
        "dorm_legit_fpr": (
            float(pred[cohorts["dorm_legit"]].mean()) if cohorts["dorm_legit"].any() else 0.0
        ),
        "dorm_mule_rec": (
            float(pred[cohorts["dorm_mule"]].mean()) if cohorts["dorm_mule"].any() else 0.0
        ),
        "new_acct_fpr": (
            float(pred[cohorts["new_acct_legit"]].mean())
            if cohorts["new_acct_legit"].any()
            else 0.0
        ),
        "train_eval_s": elapsed,
    }
    typ = _typology_metrics(test_df, te_raw, pred)
    cur = _currency_metrics(test_df, te_raw, pred)
    return row, typ, cur


def main() -> None:
    base_cols = list(graph_features.FEATURE_COLS)
    beh_cols = list(behaviour_features.BEHAVIOUR_FEATURE_COLS)
    peer_cols = list(peer_features.PEER_FEATURE_COLS)
    p2_cols = base_cols + beh_cols

    configs: list[tuple[str, list[str]]] = [
        ("A_p05_baseline", base_cols),
        ("B_phase2_all", p2_cols),
        ("C_phase3_all", p2_cols + peer_cols),
        *[
            (f"D_p2+{gname}", p2_cols + gcols)
            for gname, gcols in PEER_GROUPS.items()
        ],
    ]

    all_rows: list[dict] = []
    typ_rows: list[dict] = []
    cur_rows: list[dict] = []
    seed_meta: list[dict] = []

    print(f"SYNTHETIC Phase 3 controlled benchmark | seeds={SEEDS}\n")
    for seed in SEEDS:
        r_start, _ = _rss_mb()
        raw = aml_data.realistic_mock_aml_frames(seed=seed)
        df = aml_data.load_aml_frame(raw)
        del raw

        t0 = time.perf_counter()
        pf, _ = graph_features.prior_features(df)
        dt_prior = time.perf_counter() - t0

        t1 = time.perf_counter()
        bf, _ = behaviour_features.behavioural_features(df)
        dt_beh = time.perf_counter() - t1

        assert len(pf) == len(bf)
        assert pf["ts"].equals(bf["ts"])
        assert pf["from_account"].equals(bf["from_account"])
        assert pf["to_account"].equals(bf["to_account"])
        combined = pd.concat([pf, bf[beh_cols]], axis=1)
        del df, pf, bf

        tr_raw, va_raw, te_raw = model.time_split(combined)
        cohorts = _build_cohorts(combined, te_raw)

        t2 = time.perf_counter()
        tr_p, _, peer_base = peer_features.build_train_peer_features(
            tr_raw, bucket="1D", min_peer_size=30
        )
        dt_tr_peer = time.perf_counter() - t2

        t3 = time.perf_counter()
        va_p, _ = peer_features.transform_peer_features(va_raw, peer_base)
        te_p, _ = peer_features.transform_peer_features(te_raw, peer_base)
        dt_ev_peer = time.perf_counter() - t3

        # Confirm zero dropped rows and identical test transactions across all configs.
        assert len(tr_p) == len(tr_raw) and len(va_p) == len(va_raw) and len(te_p) == len(te_raw)
        digest_raw = _test_digest(te_raw)
        digest_peer = _test_digest(te_p)
        assert digest_raw == digest_peer, "Test transaction mismatch after peer transform"

        tr_fb_rate = {
            c: peer_base.fallback_counts[c] / max(len(tr_p), 1) for c in peer_cols
        }
        va_fb = _eval_fallback_counts(va_raw, peer_base)
        te_fb = _eval_fallback_counts(te_raw, peer_base)
        te_fb_rate = {c: te_fb[c] / max(len(te_p), 1) for c in peer_cols}
        _, r_peak = _rss_mb()

        meta = {
            "seed": seed,
            "n_rows": len(combined),
            "n_train": len(tr_p),
            "n_valid": len(va_p),
            "n_test": len(te_p),
            "test_positives": int(te_p["is_laundering"].sum()),
            "test_prevalence": float(te_p["is_laundering"].mean()),
            "max_possible_recall_at_1pct": float(
                min(1.0, max(1, int(0.01 * len(te_p))) / max(int(te_p["is_laundering"].sum()), 1))
            ),
            "test_digest": digest_raw,
            "dropped_rows": 0,
            "prior_s": dt_prior,
            "beh_s": dt_beh,
            "train_peer_s": dt_tr_peer,
            "eval_peer_s": dt_ev_peer,
            "rss_start_mb": r_start,
            "rss_peak_mb": r_peak,
            "cohort_sizes": {k: int(v.sum()) for k, v in cohorts.items()},
            "peer_cohort_count": len(peer_base.cohort_stats),
            "whale_src_count": (
                peer_base.cohort_stats[("src", "whale", "burst_3d")].count
                if ("src", "whale", "burst_3d") in peer_base.cohort_stats
                else 0
            ),
            "train_fallback_rate": tr_fb_rate,
            "valid_fallback_rate": {c: va_fb[c] / max(len(va_p), 1) for c in peer_cols},
            "test_fallback_rate": te_fb_rate,
        }
        seed_meta.append(meta)
        print(
            f"[seed={seed}] rows={len(combined):,} (tr={len(tr_p):,}, va={len(va_p):,}, "
            f"te={len(te_p):,}, te_pos={meta['test_positives']}, "
            f"te_prev={meta['test_prevalence']:.3%}, digest={digest_raw}) "
            f"prior={dt_prior:.2f}s beh={dt_beh:.2f}s "
            f"tr_peer={dt_tr_peer:.2f}s ev_peer={dt_ev_peer:.2f}s peak_rss={r_peak:.1f}MB"
        )
        print(
            f"  cohorts={meta['cohort_sizes']} | peer_cohorts={meta['peer_cohort_count']} "
            f"whale_src_n={meta['whale_src_count']}"
        )

        del combined, tr_raw, va_raw, te_raw
        for exp_name, fcols in configs:
            row, typ, cur = _eval_config(exp_name, tr_p, va_p, te_p, fcols, cohorts)
            row["seed"] = seed
            all_rows.append(row)
            if exp_name in ("A_p05_baseline", "B_phase2_all", "C_phase3_all"):
                for t in typ:
                    typ_rows.append({"seed": seed, "experiment": exp_name, **t})
                for c in cur:
                    cur_rows.append({"seed": seed, "experiment": exp_name, **c})

        del tr_p, va_p, te_p

    res = pd.DataFrame(all_rows)
    agg_cols = [
        "n_features", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr",
        "brier_raw", "brier_cal", "recall_at_1pct", "precision_at_1pct",
        "recall_at_5pct", "precision_at_5pct", "hub_fpr", "dorm_legit_fpr",
        "dorm_mule_rec", "new_acct_fpr", "train_eval_s",
    ]
    mean_df = res.groupby("experiment", sort=False)[agg_cols].mean()
    std_df = res.groupby("experiment", sort=False)[agg_cols].std(ddof=0)

    print("\n=== MEAN ACROSS SEEDS (SYNTHETIC) ===")
    with pd.option_context("display.max_columns", 25, "display.width", 260):
        print(mean_df.round(4).to_string())

    print("\n=== STD ACROSS SEEDS (SYNTHETIC) ===")
    with pd.option_context("display.max_columns", 25, "display.width", 260):
        print(std_df.round(4).to_string())

    typ_summary = []
    if typ_rows:
        tdf = pd.DataFrame(typ_rows)
        tmean = tdf.groupby(["experiment", "pattern"])[
            ["support", "tp_thr", "recall_thr", "recall_at_2pct", "tp_over_tp_plus_global_fp"]
        ].mean()
        print("\n=== PER-TYPOLOGY RECALL (MEAN ACROSS SEEDS, SYNTHETIC) ===")
        print(tmean.round(4).to_string())
        typ_summary = tmean.reset_index().to_dict(orient="records")

    cur_summary = []
    if cur_rows:
        cdf = pd.DataFrame(cur_rows)
        cmean = cdf.groupby(["experiment", "currency"])[
            ["support", "positives", "pr_auc", "roc_auc", "f1", "fpr", "recall"]
        ].mean()
        print("\n=== PER-CURRENCY METRICS (MEAN ACROSS SEEDS, SYNTHETIC) ===")
        print(cmean.round(4).to_string())
        cur_summary = cmean.reset_index().to_dict(orient="records")

    payload = {
        "label": "SYNTHETIC_ONLY",
        "seeds": SEEDS,
        "seed_metadata": seed_meta,
        "per_seed_results": all_rows,
        "mean_results": mean_df.reset_index().to_dict(orient="records"),
        "std_results": std_df.reset_index().to_dict(orient="records"),
        "typology_mean": typ_summary,
        "currency_mean": cur_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved machine-readable results to {OUT_JSON}")


if __name__ == "__main__":
    main()
