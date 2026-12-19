"""Real NFPC Phase 1 validation script for Phase 5A Intelligence Engine.

Runs strictly out-of-core in DuckDB (`memory_limit='1GB'`, `threads=2`), reads
existing frozen artifacts read-only, NEVER modifies Phase 1–5.1 outputs, and
writes all derived intelligence tables & validation JSON strictly outside Git
under `D:\\MULEGUARD_DATA\\nfpc\\intelligence\\`.

Leakage rules:
- Quarantined columns (`is_mule`, `mule_flag_date`, `alert_reason`,
  `flagged_by_branch`, `freeze_date`, `unfreeze_date`, `account_status`) are
  NEVER included in feature generation, LOAO peer fitting, clustering, or
  model attribution.
- `train_labels.csv` (`is_mule` ONLY) is loaded in a separate retrospective
  evaluation block strictly for the 24,023 training accounts — test labels do
  not exist and are never referenced.
"""

from __future__ import annotations

import ctypes
import json
import math
import time
from ctypes import wintypes
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aml.nfpc_cluster_risk import (
    build_shared_cp_backbone,
    compute_temporal_coactivity,
    detect_louvain_communities,
    find_connected_components,
    score_clusters,
)
from aml.nfpc_flow import build_flow_features, extract_flow_evidence_events
from aml.nfpc_patterns import build_pattern_features, compute_account_loao_peers
from backend.explain_v2 import (
    build_account_explanation_v2,
    build_network_explanation_v2,
    compute_grouped_occlusion_attribution,
)

RAW_DIR = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main\EDA-Phase-1"
)
DATA_ROOT = Path(r"D:\MULEGUARD_DATA\nfpc")
TX_PARQUET = DATA_ROOT / "parquet" / "transactions.parquet"
FEAT_PARQUET = DATA_ROOT / "features" / "account_features.parquet"
MODEL_PATH = DATA_ROOT / "models" / "hgb_all_114_v1.joblib"
RUN_PARQUET = DATA_ROOT / "models" / "runs" / "run_2bbd338835f7.parquet"
ACCOUNTS_CSV = RAW_DIR / "accounts.csv"
TRAIN_LABELS_CSV = RAW_DIR / "train_labels.csv"
OUT_DIR = DATA_ROOT / "intelligence"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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


def get_rss_mb() -> tuple[float, float]:
    """Return `(current_rss_mb, peak_rss_mb)` from Win32 `K32GetProcessMemoryInfo`."""
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = k32.K32GetProcessMemoryInfo(
        k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        return (0.0, 0.0)
    return (
        round(counters.WorkingSetSize / (1024 * 1024), 2),
        round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
    )


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def _sql_quote(p: Path) -> str:
    return "'" + p.as_posix().replace("'", "''") + "'"


def _indicator_enrichment(
    y: np.ndarray,
    flag: np.ndarray,
    base_rate: float,
) -> dict:
    flagged = int(flag.sum())
    tp = int((flag & (y == 1)).sum())
    total_pos = int((y == 1).sum())
    prec = tp / flagged if flagged > 0 else 0.0
    rec = tp / total_pos if total_pos > 0 else 0.0
    lo, hi = wilson_ci(tp, flagged)
    return {
        "flagged_accounts": flagged,
        "true_positives": tp,
        "precision": round(prec, 5),
        "precision_wilson_95ci": [lo, hi],
        "recall": round(rec, 5),
        "enrichment_vs_base": round(prec / base_rate, 3) if base_rate > 0 and flagged > 0 else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=2")
    con.execute(
        f"CREATE OR REPLACE VIEW transactions AS "
        f"SELECT * FROM read_parquet({_sql_quote(TX_PARQUET)})"
    )
    # Strict safe accounts projection — NO freeze_date, unfreeze_date, account_status.
    con.execute(
        f"""
        CREATE OR REPLACE VIEW accounts_safe AS
        SELECT
            account_id,
            TRY_CAST(account_opening_date AS DATE) AS account_opening_date,
            branch_code,
            product_family,
            rural_branch,
            'INR' AS currency
        FROM read_csv_auto({_sql_quote(ACCOUNTS_CSV)})
        """
    )

    n_accts = int(con.execute("SELECT count(*) FROM accounts_safe").fetchall()[0][0])
    n_tx = int(con.execute("SELECT count(*) FROM transactions").fetchall()[0][0])
    n_rev = int(
        con.execute("SELECT count(*) FROM transactions WHERE is_reversal").fetchall()[0][0]
    )
    ts_min, ts_max = con.execute(
        "SELECT min(transaction_timestamp), max(transaction_timestamp) FROM transactions"
    ).fetchall()[0]

    # 1. Flow features (24h primary match window)
    t_s = time.perf_counter()
    flow_path = OUT_DIR / "account_flow_features.parquet"
    flow_df = build_flow_features(
        con,
        tx_source="transactions",
        match_window_hours=24,
        accounts_view="accounts_safe",
        out_parquet=flow_path,
    )
    timings["flow_features_sec"] = round(time.perf_counter() - t_s, 2)
    print(f"[1/6] flow_features: {flow_df.shape} in {timings['flow_features_sec']}s")

    # 2. Pattern features
    t_s = time.perf_counter()
    pat_path = OUT_DIR / "account_pattern_features.parquet"
    pat_df = build_pattern_features(
        con,
        tx_source="transactions",
        accounts_view="accounts_safe",
        out_parquet=pat_path,
    )
    timings["pattern_features_sec"] = round(time.perf_counter() - t_s, 2)
    print(f"[2/6] pattern_features: {pat_df.shape} in {timings['pattern_features_sec']}s")

    # 3. Load train_labels ONLY for fit_account_ids (peer baseline) + retrospective eval
    labels_df = con.execute(
        f"SELECT account_id, is_mule FROM read_csv_auto({_sql_quote(TRAIN_LABELS_CSV)})"
    ).df()
    labels_df["account_id"] = labels_df["account_id"].astype(str)
    labels_df["is_mule"] = labels_df["is_mule"].astype(int)
    train_ids = set(labels_df["account_id"])

    # 4. LOAO account-level peers (fitted STRICTLY on training accounts only!)
    t_s = time.perf_counter()
    peer_in = pat_df.merge(
        flow_df[["account_id", "currency", "gross_inflow_amt", "pass_through_ratio_window"]],
        on="account_id",
        how="left",
    )
    peer_df = compute_account_loao_peers(
        peer_in,
        fit_account_ids=train_ids,
        min_peer_size=20,
        branch_min_peer_size=10,
    )
    peer_path = OUT_DIR / "account_loao_peers.parquet"
    con.register("_peer_df", peer_df)
    con.execute(f"COPY _peer_df TO {_sql_quote(peer_path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.unregister("_peer_df")
    timings["loao_peers_sec"] = round(time.perf_counter() - t_s, 2)
    print(f"[3/6] loao_peers: {peer_df.shape} in {timings['loao_peers_sec']}s")

    # 5. Network Risk & Temporal Co-activity (min_shared_cp=2 and 3)
    t_s = time.perf_counter()
    run_scores = con.execute(
        f"SELECT account_id, model_score, prediction_source "
        f"FROM read_parquet({_sql_quote(RUN_PARQUET)})"
    ).df()
    cluster_results: dict[str, dict] = {}
    top_min3_row: dict | None = None
    top_min3_cps: list[str] = []

    for min_cp in (2, 3):
        edges_df, cp_map_df = build_shared_cp_backbone(
            con,
            tx_source="transactions",
            min_shared_cp=min_cp,
            accounts_view="accounts_safe",
        )
        coact_df = compute_temporal_coactivity(
            con, cp_map_df, tx_source="transactions", windows_hours=(1, 24, 168)
        )
        comps_df, mems_df = find_connected_components(edges_df, cp_map_df=cp_map_df)
        scored_df = score_clusters(
            comps_df, mems_df, edges_df, coactivity_df=coact_df, run_scores_df=run_scores
        )
        c_path = OUT_DIR / f"cluster_risk_scores_min{min_cp}.parquet"
        con.register("_scored_df", scored_df)
        con.execute(f"COPY _scored_df TO {_sql_quote(c_path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.unregister("_scored_df")

        # Retrospective train-only enrichment of clusters
        mem_lbl = mems_df.merge(labels_df, on="account_id", how="inner")
        c_lbl = mem_lbl.groupby("component_id").agg(
            train_members=("account_id", "count"),
            train_mules=("is_mule", "sum"),
        ).reset_index()
        eval_c = scored_df.merge(c_lbl, on="component_id", how="left")
        eval_c["train_members"] = eval_c["train_members"].fillna(0).astype(int)
        eval_c["train_mules"] = eval_c["train_mules"].fillna(0).astype(int)
        top20 = eval_c.head(20)
        eligible = eval_c[eval_c["train_members"] >= 2]
        perm_info: dict = {"tested_clusters": int(len(eligible))}
        if len(eligible) >= 5 and eligible["train_mules"].sum() > 0:
            rng = np.random.default_rng(42)
            prio = eligible["cluster_priority_score"].to_numpy(dtype=float)
            rate = (eligible["train_mules"] / eligible["train_members"]).to_numpy(dtype=float)
            obs_corr = float(np.corrcoef(prio, rate)[0, 1]) if np.std(prio) > 0 else 0.0
            ge_cnt = 0
            for _ in range(1000):
                p_rate = rng.permutation(rate)
                c_val = float(np.corrcoef(prio, p_rate)[0, 1]) if np.std(prio) > 0 else 0.0
                if c_val >= obs_corr:
                    ge_cnt += 1
            perm_info.update({
                "obs_pearson_priority_vs_mule_rate": round(obs_corr, 4),
                "perm_p_value_1000": round((ge_cnt + 1) / 1001.0, 5),
            })

        louv = detect_louvain_communities(edges_df) if min_cp == 3 else None
        cluster_results[f"min_shared_cp_{min_cp}"] = {
            "edge_count": int(len(edges_df)),
            "multi_account_components": int(len(scored_df)),
            "coactive_edges_1h": int(coact_df["is_coactive_1h"].sum()) if not coact_df.empty else 0,
            "coactive_edges_24h": (
                int(coact_df["is_coactive_24h"].sum()) if not coact_df.empty else 0
            ),
            "coactive_edges_7d": int(coact_df["is_coactive_7d"].sum()) if not coact_df.empty else 0,
            "top_20_train_mules": int(top20["train_mules"].sum()),
            "top_20_train_members": int(top20["train_members"].sum()),
            "top_20_mule_rate": round(
                float(top20["train_mules"].sum() / top20["train_members"].sum()), 5
            ) if top20["train_members"].sum() > 0 else 0.0,
            "priority_correlation_perm": perm_info,
            "louvain_pairwise_ari_mean": louv["pairwise_ari_mean"] if louv else None,
        }
        if min_cp == 3 and not scored_df.empty:
            top_min3_row = scored_df.iloc[0].to_dict()
            cid0 = str(top_min3_row["component_id"])
            c_accts = set(mems_df.loc[mems_df["component_id"] == cid0, "account_id"])
            top_min3_cps = sorted(
                set(
                    cp_map_df.loc[
                        cp_map_df["account_a"].isin(c_accts)
                        & cp_map_df["account_b"].isin(c_accts),
                        "counterparty_id",
                    ].astype(str)
                )
            )[:15]

    timings["cluster_risk_sec"] = round(time.perf_counter() - t_s, 2)
    print(f"[4/6] cluster_risk (min2+min3): in {timings['cluster_risk_sec']}s")

    # 6. Cutoff causality check (200 deterministic accounts, midpoint cutoff)
    t_s = time.perf_counter()
    mid_cutoff = "2024-06-01 00:00:00"
    sample_accts = con.execute(
        "SELECT account_id FROM accounts_safe ORDER BY account_id LIMIT 200"
    ).df()["account_id"].tolist()
    con.register("_sample_accts", pd.DataFrame({"account_id": sample_accts}))
    flow_mid = build_flow_features(
        con,
        tx_source="(SELECT t.* FROM transactions t JOIN _sample_accts s USING (account_id))",
        cutoff_ts=mid_cutoff,
    )
    con.unregister("_sample_accts")
    full_sub = flow_df[flow_df["account_id"].isin(sample_accts)].set_index("account_id")
    mid_sub = flow_mid.set_index("account_id")
    causal_ok = bool(
        (mid_sub["total_tx_cnt"] <= full_sub.loc[mid_sub.index, "total_tx_cnt"]).all()
        and (
            pd.to_datetime(mid_sub["last_tx_ts"]) <= pd.Timestamp(mid_cutoff)
        ).all()
    )
    timings["causality_check_sec"] = round(time.perf_counter() - t_s, 2)

    # 7. Match-window sensitivity (1h vs 24h vs 168h on training accounts)
    t_s = time.perf_counter()
    win_sensitivity: dict[str, dict] = {}
    for wh in (1, 168):
        con.register("_tr_ids", labels_df[["account_id"]])
        f_w = build_flow_features(
            con,
            tx_source="(SELECT t.* FROM transactions t JOIN _tr_ids r USING (account_id))",
            match_window_hours=wh,
        )
        con.unregister("_tr_ids")
        jw = labels_df.merge(
            f_w[["account_id", "pass_through_ratio_window", "holding_time_median_min"]],
            on="account_id",
            how="left",
        )
        yw = jw["is_mule"].to_numpy(dtype=int)
        ptw = jw["pass_through_ratio_window"].fillna(0.0).to_numpy(dtype=float)
        base_r = float(yw.mean())
        win_sensitivity[f"{wh}h"] = {
            "univariate_roc_auc": round(float(roc_auc_score(yw, ptw)), 4),
            "pt_ge_0_70": _indicator_enrichment(yw, ptw >= 0.70, base_r),
        }
    timings["window_sensitivity_sec"] = round(time.perf_counter() - t_s, 2)
    print(f"[5/6] causality + sensitivity in {timings['window_sensitivity_sec']}s")

    # 8. Retrospective training-label-only evaluation of Phase 5A indicators
    ev = (
        labels_df
        .merge(flow_df, on="account_id", how="left")
        .merge(pat_df.drop(columns=["tx_cnt", "distinct_cp_cnt"]), on="account_id", how="left")
        .merge(peer_df, on="account_id", how="left")
    )
    y = ev["is_mule"].to_numpy(dtype=int)
    base_rate = float(y.mean())

    auc_table: dict[str, float] = {}
    for col in (
        "pass_through_ratio_window",
        "pt_1h_event_cnt",
        "holding_time_median_min",
        "repeated_flow_cycle_cnt",
        "cp_hhi_shift",
        "new_cp_late_tx_share",
        "max_tx_1h",
        "max_tx_24h",
        "max_tx_7d",
        "reactivation_count_30d",
        "reactivation_count_90d",
        "peak_to_median_monthly_ratio",
        "last_active_month_share",
        "first_30d_tx_share",
        "band_40k_50k_share",
        "band_45k_50k_share",
        "exact_repeat_amt_share",
        "same_day_same_cp_multi_debit_cnt",
        "tx_cnt_peer_z",
        "distinct_cp_cnt_peer_z",
        "tx_cnt_branch_z",
        "distinct_cp_branch_z",
    ):
        vals = pd.to_numeric(ev[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        auc_table[col] = round(float(roc_auc_score(y, vals)), 4)

    win_sensitivity["24h"] = {
        "univariate_roc_auc": auc_table["pass_through_ratio_window"],
        "pt_ge_0_70": _indicator_enrichment(
            y, ev["pass_through_ratio_window"].fillna(0.0).to_numpy() >= 0.70, base_rate
        ),
    }

    enrichments = {
        "pt_ratio_ge_0_70_hold_le_120m": _indicator_enrichment(
            y,
            (ev["pass_through_ratio_window"].fillna(0.0) >= 0.70)
            & (ev["holding_time_median_min"].fillna(1e9) <= 120.0),
            base_rate,
        ),
        "reactivation_90d_ge_1": _indicator_enrichment(
            y, ev["reactivation_count_90d"].fillna(0) >= 1, base_rate
        ),
        "band_45k_50k_share_ge_0_25": _indicator_enrichment(
            y, ev["band_45k_50k_share"].fillna(0.0) >= 0.25, base_rate
        ),
        "same_day_multi_debit_ge_3": _indicator_enrichment(
            y, ev["same_day_same_cp_multi_debit_cnt"].fillna(0) >= 3, base_rate
        ),
        "first_30d_tx_share_ge_0_50": _indicator_enrichment(
            y, ev["first_30d_tx_share"].fillna(0.0) >= 0.50, base_rate
        ),
        "tx_cnt_branch_z_ge_2_0": _indicator_enrichment(
            y, ev["tx_cnt_branch_z"].fillna(0.0) >= 2.0, base_rate
        ),
        "distinct_cp_branch_z_ge_2_0": _indicator_enrichment(
            y, ev["distinct_cp_branch_z"].fillna(0.0) >= 2.0, base_rate
        ),
    }

    # 9. Explain v2 reproducibility check + sample dossiers (read-only frozen model)
    t_s = time.perf_counter()
    top_oof = (
        run_scores[run_scores["prediction_source"] == "cv_oof"]
        .sort_values("model_score", ascending=False)
        .iloc[0]
    )
    top_aid = str(top_oof["account_id"])
    top_score = float(top_oof["model_score"])

    bundle = joblib.load(MODEL_PATH)
    feat_all = con.execute(
        f"SELECT * FROM read_parquet({_sql_quote(FEAT_PARQUET)})"
    ).df()
    # Reference medians/modes computed strictly on training accounts!
    tr_feat = feat_all[feat_all["account_id"].isin(train_ids)]
    ref_vals: dict = {}
    cat_set = set(bundle["categorical_cols"])
    for col in bundle["ordered_cols"]:
        if col in cat_set:
            modes = tr_feat[col].dropna().astype(str).mode()
            ref_vals[col] = modes.iloc[0] if not modes.empty else "MISSING"
        else:
            ref_vals[col] = float(pd.to_numeric(tr_feat[col], errors="coerce").median())

    top_feat_row = feat_all[feat_all["account_id"] == top_aid].iloc[0].to_dict()
    top_flow_row = flow_df[flow_df["account_id"] == top_aid].iloc[0].to_dict()
    top_pat_row = pat_df[pat_df["account_id"] == top_aid].iloc[0].to_dict()
    top_peer_row = peer_df[peer_df["account_id"] == top_aid].iloc[0].to_dict()
    top_events = extract_flow_evidence_events(con, top_aid, match_window_hours=24, limit=5)
    occ = compute_grouped_occlusion_attribution(bundle, top_feat_row, ref_vals)

    d_kwargs = dict(
        feature_row=top_feat_row,
        flow_row=top_flow_row,
        pattern_row=top_pat_row,
        peer_row=top_peer_row,
        flow_events=top_events,
        model_score=top_score,
        prediction_source="cv_oof",
        model_id=bundle["model_id"],
        occlusion=occ,
    )
    dossier_a = build_account_explanation_v2(top_aid, **d_kwargs)
    dossier_b = build_account_explanation_v2(top_aid, **d_kwargs)
    ev_repro_ok = (
        [i["evidence_id"] for i in dossier_a["items"]]
        == [i["evidence_id"] for i in dossier_b["items"]]
    )

    net_dossier = (
        build_network_explanation_v2(top_min3_row, shared_cp_sample=top_min3_cps)
        if top_min3_row is not None
        else None
    )
    timings["explain_v2_sec"] = round(time.perf_counter() - t_s, 2)
    timings["total_sec"] = round(time.perf_counter() - t0, 2)

    cur_rss, peak_rss = get_rss_mb()

    # Check completeness & missingness
    zero_tx_flow = int((flow_df["has_tx"] == 0).sum())
    branch_levels = peer_df["branch_peer_level"].value_counts().to_dict()
    non_finite_flow = int(
        np.isinf(flow_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)).sum()
    )
    non_finite_pat = int(
        np.isinf(pat_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)).sum()
    )
    non_finite_peer = int(
        (~np.isfinite(peer_df.select_dtypes(include=[np.number]).to_numpy(dtype=float))).sum()
    )

    summary = {
        "dataset": {
            "accounts": n_accts,
            "transactions": n_tx,
            "reversals": n_rev,
            "timestamp_min": str(ts_min),
            "timestamp_max": str(ts_max),
            "train_accounts": int(len(labels_df)),
            "train_mules": int(y.sum()),
            "train_prevalence": round(base_rate, 6),
        },
        "checks": {
            "flow_rows": int(len(flow_df)),
            "pattern_rows": int(len(pat_df)),
            "peer_rows": int(len(peer_df)),
            "zero_tx_accounts_preserved": zero_tx_flow,
            "non_finite_flow_inf": non_finite_flow,
            "non_finite_pattern_inf": non_finite_pat,
            "non_finite_peer_any": non_finite_peer,
            "cutoff_causality_200_acct_sample_ok": causal_ok,
            "explain_v2_evidence_id_reproducible": ev_repro_ok,
            "branch_peer_level_counts": {str(k): int(v) for k, v in branch_levels.items()},
        },
        "indicator_distributions": {
            "accounts_with_pt_1h_events": int((flow_df["pt_1h_event_cnt"] > 0).sum()),
            "accounts_with_reactivation_90d": int((pat_df["reactivation_count_90d"] > 0).sum()),
            "accounts_with_band_45k_50k": int((pat_df["band_45k_50k_cnt"] > 0).sum()),
            "accounts_with_same_day_split_proxy": int(
                (pat_df["same_day_same_cp_multi_debit_cnt"] > 0).sum()
            ),
            "median_pass_through_ratio_active": round(
                float(flow_df.loc[flow_df["has_tx"] == 1, "pass_through_ratio_window"].median()), 4
            ),
            "p90_pass_through_ratio_active": round(
                float(
                    flow_df.loc[
                        flow_df["has_tx"] == 1, "pass_through_ratio_window"
                    ].quantile(0.9)
                ),
                4,
            ),
            "median_holding_time_min_active": round(
                float(flow_df["holding_time_median_min"].dropna().median()), 2
            ),
        },
        "retrospective_train_only_eval": {
            "note": (
                "Evaluated strictly on 24,023 training accounts (263 labelled mules). "
                "Test labels are unavailable and never accessed."
            ),
            "univariate_roc_auc": auc_table,
            "threshold_enrichments": enrichments,
            "match_window_sensitivity": win_sensitivity,
        },
        "cluster_risk": cluster_results,
        "sample_explain_v2": {
            "top_cv_oof_account": dossier_a,
            "top_min3_cluster": net_dossier,
        },
        "performance": {
            "timings_sec": timings,
            "current_rss_mb": cur_rss,
            "peak_rss_mb": peak_rss,
        },
    }

    out_json = OUT_DIR / "phase5a_validation.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[6/6] Saved {out_json}")
    print(
        f"DONE in {timings['total_sec']}s | current_rss={cur_rss} MB | peak_rss={peak_rss} MB"
    )


if __name__ == "__main__":
    main()
