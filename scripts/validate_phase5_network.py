"""Retrospective validation of Phase 5.1 Coordinated Network Discovery on NFPC Phase 1.

STRICT RULES:
- Graph construction, connected components, and Louvain communities are 100% label-free.
- `train_labels.csv` (`is_mule`) is read SOLELY AFTER graph construction to evaluate
  retrospective mule-mule pair enrichment and run a 1,000-shuffle permutation analysis
  (both unstratified AND degree-stratified to control for account-activity confounding).
- `test_accounts.csv` labels do not exist locally and are NEVER accessed.
- All outputs are saved outside Git under `D:\\MULEGUARD_DATA\\nfpc\\network\\`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from aml.nfpc_data import open_duckdb  # noqa: E402
from aml.nfpc_network import (  # noqa: E402
    DEFAULT_LOUVAIN_SEEDS,
    build_shared_cp_backbone,
    compute_network_stats,
    detect_louvain_communities,
    find_bounded_bipartite_paths,
    find_connected_components,
)

WORK_DIR = Path(r"D:\MULEGUARD_DATA\nfpc")
RAW_DIR = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\EDA-Phase-1"
)
TX_PQ = WORK_DIR / "parquet" / "transactions.parquet"
ACCOUNTS_CSV = RAW_DIR / "accounts.csv"
TRAIN_LABELS_CSV = RAW_DIR / "train_labels.csv"
OUT_DIR = WORK_DIR / "network"
OUT_JSON = OUT_DIR / "phase5_1_validation.json"

N_PERMUTATIONS = 1000
PERM_SEED = 42


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("pf", wt.DWORD),
        ("peak_ws", ctypes.c_size_t),
        ("ws", ctypes.c_size_t),
        ("qppp", ctypes.c_size_t),
        ("qpp", ctypes.c_size_t),
        ("qpnp", ctypes.c_size_t),
        ("qnp", ctypes.c_size_t),
        ("pfu", ctypes.c_size_t),
        ("ppfu", ctypes.c_size_t),
    ]


def _mem_mb() -> tuple[float, float]:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    p = _PMC()
    p.cb = ctypes.sizeof(p)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb):
        return -1.0, -1.0
    return round(p.ws / 1048576, 1), round(p.peak_ws / 1048576, 1)


def _permutation_test(
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    y_train: np.ndarray,
    strata: np.ndarray | None,
    n_perm: int = N_PERMUTATIONS,
    seed: int = PERM_SEED,
) -> dict:
    """Exact Monte Carlo permutation test for mule-mule edge count.

    Uses `(sum(null >= obs) + 1) / (n_perm + 1)` empirical p-value so p is never zero.
    When `strata` is supplied, labels are shuffled strictly within each stratum
    (e.g. bipartite counterparty-degree decile bins) to control for degree confounding.
    """
    n_edges = len(u_idx)
    if n_edges == 0:
        return {"observed_mm_edges": 0, "null_mean": 0.0, "p_value": 1.0, "enrichment": None}

    obs_mm = int((y_train[u_idx] & y_train[v_idx]).sum())
    rng = np.random.default_rng(seed)
    null_counts = np.empty(n_perm, dtype=np.int64)

    stratum_indices: list[np.ndarray] | None = None
    if strata is not None:
        stratum_indices = [
            np.flatnonzero(strata == s) for s in np.unique(strata)
        ]

    for i in range(n_perm):
        if stratum_indices is None:
            yp = rng.permutation(y_train)
        else:
            yp = y_train.copy()
            for idx in stratum_indices:
                if len(idx) > 1:
                    yp[idx] = yp[rng.permutation(idx)]
        null_counts[i] = int((yp[u_idx] & yp[v_idx]).sum())

    null_mean = float(null_counts.mean())
    null_std = float(null_counts.std())
    p_val = float((int((null_counts >= obs_mm).sum()) + 1) / (n_perm + 1))
    enrichment = float(obs_mm / null_mean) if null_mean > 0 else None
    return {
        "n_train_edges": int(n_edges),
        "observed_mm_edges": obs_mm,
        "observed_mm_rate": round(obs_mm / n_edges, 6),
        "null_mean": round(null_mean, 3),
        "null_std": round(null_std, 3),
        "null_p95": float(np.percentile(null_counts, 95)),
        "null_p99": float(np.percentile(null_counts, 99)),
        "null_max": int(null_counts.max()),
        "enrichment_vs_null": round(enrichment, 2) if enrichment is not None else None,
        "empirical_p_value": round(p_val, 6),
        "n_permutations": int(n_perm),
        "seed": int(seed),
    }


def _evaluate_train_edges(
    train_pairs: pd.DataFrame,
    acct_index: dict[str, int],
    y_train: np.ndarray,
    deg_strata: np.ndarray,
    n_perm: int = N_PERMUTATIONS,
) -> dict:
    u = train_pairs["account_a"].map(acct_index).to_numpy(dtype=np.int32)
    v = train_pairs["account_b"].map(acct_index).to_numpy(dtype=np.int32)
    return {
        "unstratified": _permutation_test(u, v, y_train, strata=None, n_perm=n_perm),
        "degree_stratified": _permutation_test(
            u, v, y_train, strata=deg_strata, n_perm=n_perm
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    con = open_duckdb(
        memory_limit="1GB",
        threads=2,
        temp_directory=WORK_DIR / "duckdb_tmp",
        preserve_insertion_order=False,
    )
    try:
        con.execute(
            "CREATE OR REPLACE VIEW transactions AS "
            f"SELECT * FROM read_parquet('{TX_PQ.as_posix()}')"
        )
        # Safe accounts view only (explicitly excludes freeze_date/unfreeze_date/account_status).
        con.execute(
            f"CREATE OR REPLACE VIEW accounts_safe AS "
            f"SELECT account_id, branch_code FROM read_csv_auto('{ACCOUNTS_CSV.as_posix()}')"
        )

        # Degree of each account in the original bipartite graph (for stratified permutation null).
        deg_df = con.execute(
            """
            SELECT account_id, count(DISTINCT counterparty_id) AS cp_deg
            FROM transactions
            GROUP BY 1
            """
        ).df()

        # Load training labels STRICTLY for post-hoc retrospective evaluation (never graph build!).
        tr_df = con.execute(
            f"""
            SELECT account_id, is_mule FROM read_csv('{TRAIN_LABELS_CSV.as_posix()}',
                header=true,
                columns={{'account_id':'VARCHAR','is_mule':'BIGINT',
                         'mule_flag_date':'DATE','alert_reason':'VARCHAR',
                         'flagged_by_branch':'DOUBLE'}},
                nullstr=['','NA','NULL','null','None'])
            ORDER BY account_id
            """
        ).df()
        tr_eval = tr_df.merge(deg_df, on="account_id", how="left")
        tr_eval["cp_deg"] = tr_eval["cp_deg"].fillna(0).astype(int)
        # Quantile degree bins (0-tx separate, active split into 10 quantiles).
        strata = np.zeros(len(tr_eval), dtype=np.int32)
        active = tr_eval["cp_deg"] > 0
        strata[active] = pd.qcut(
            tr_eval.loc[active, "cp_deg"], q=10, labels=False, duplicates="drop"
        ).to_numpy(dtype=np.int32) + 1
        y_train = tr_eval["is_mule"].to_numpy(dtype=np.int8)
        acct_index = {aid: i for i, aid in enumerate(tr_eval["account_id"].astype(str))}
        train_set = set(acct_index)

        results: dict = {
            "evaluation_notice": (
                "RETROSPECTIVE TRAINING-LABEL EVALUATION ONLY. "
                "Graphs, components, and Louvain communities are built 100% label-free. "
                "Test labels are never accessed."
            ),
            "train_accounts": int(len(tr_eval)),
            "train_mules": int(y_train.sum()),
            "thresholds": {},
        }

        # Threshold 1: evaluate in DuckDB (avoids 1.50M-edge Python Louvain memory spike).
        t1 = time.perf_counter()
        t1_summary = con.execute(
            """
            WITH bip AS (SELECT DISTINCT account_id, counterparty_id FROM transactions),
            pairs AS (
                SELECT DISTINCT a.account_id AS account_a, b.account_id AS account_b
                FROM bip a JOIN bip b
                    ON a.counterparty_id = b.counterparty_id AND a.account_id < b.account_id
            )
            SELECT count(*) AS total_edges,
                   count(DISTINCT account_a) + count(DISTINCT account_b) AS approx_endpoints
            FROM pairs
            """
        ).fetchall()[0]
        # Use DuckDB to count exact train mule-mule edges for threshold=1 (fast & bounded).
        con.register("_tr_only", tr_eval[["account_id", "is_mule"]])
        t1_pairs_stats = con.execute(
            """
            WITH bip AS (SELECT DISTINCT account_id, counterparty_id FROM transactions),
            pairs AS (
                SELECT DISTINCT a.account_id AS account_a, b.account_id AS account_b
                FROM bip a JOIN bip b
                    ON a.counterparty_id = b.counterparty_id AND a.account_id < b.account_id
                JOIN _tr_only t1 ON a.account_id = t1.account_id
                JOIN _tr_only t2 ON b.account_id = t2.account_id
            )
            SELECT count(*) AS train_edges,
                   sum(CASE WHEN t1.is_mule = 1 AND t2.is_mule = 1 THEN 1 ELSE 0 END) AS mm_edges
            FROM pairs p
            JOIN _tr_only t1 ON p.account_a = t1.account_id
            JOIN _tr_only t2 ON p.account_b = t2.account_id
            """
        ).fetchall()[0]
        con.unregister("_tr_only")
        n_tr_p = int(t1_pairs_stats[0])
        mm_t1 = int(t1_pairs_stats[1])
        random_mm_rate = (int(y_train.sum()) * (int(y_train.sum()) - 1) / 2) / (
            len(y_train) * (len(y_train) - 1) / 2
        )
        results["thresholds"]["min_shared_cp_1"] = {
            "total_edges": int(t1_summary[0]),
            "louvain_skipped_reason": (
                "1.50M-edge dense projection produces a low-signal hairball and is "
                "intentionally skipped for Python Louvain on 8 GB RAM."
            ),
            "train_edges": n_tr_p,
            "observed_mm_edges": mm_t1,
            "observed_mm_rate": round(mm_t1 / n_tr_p, 6),
            "expected_random_mm_rate": round(random_mm_rate, 6),
            "enrichment_vs_random": round((mm_t1 / n_tr_p) / random_mm_rate, 2),
            "elapsed_s": round(time.perf_counter() - t1, 2),
        }

        # Thresholds 2 and 3: full backbone + WCC + 5-seed Louvain + 1,000-shuffle permutations.
        for thr in (2, 3):
            t_thr = time.perf_counter()
            edges_df, cp_map_df = build_shared_cp_backbone(
                con,
                tx_source="transactions",
                min_shared_cp=thr,
                accounts_view="accounts_safe",
            )
            comps_df, _mems_df = find_connected_components(edges_df, cp_map_df)
            louvain = detect_louvain_communities(edges_df, seeds=DEFAULT_LOUVAIN_SEEDS)
            net_stats = compute_network_stats(edges_df, comps_df, cp_map_df, louvain)

            # Restrict strictly to edges where BOTH endpoints are in train_labels.csv.
            in_tr = (
                edges_df["account_a"].isin(train_set)
                & edges_df["account_b"].isin(train_set)
            )
            tr_edges = edges_df.loc[in_tr].copy()
            perm_res = _evaluate_train_edges(tr_edges, acct_index, y_train, strata)

            # Multi-mule component count on train-only evaluation (label-free clusters).
            multi_comps = comps_df[comps_df["account_count"] >= 2]
            same_branch_rate = (
                float(edges_df["same_branch"].mean()) if "same_branch" in edges_df.columns else 0.0
            )
            results["thresholds"][f"min_shared_cp_{thr}"] = {
                "network_stats": net_stats["measured"],
                "same_branch_edge_rate": round(same_branch_rate, 4),
                "louvain_modularity_by_seed": {
                    str(k): round(v, 4) for k, v in louvain["modularity_by_seed"].items()
                },
                "louvain_community_count_by_seed": louvain["community_count_by_seed"],
                "louvain_pairwise_ari_mean": louvain["pairwise_ari_mean"],
                "louvain_pairwise_ari_min": louvain["pairwise_ari_min"],
                "multi_account_components": int(len(multi_comps)),
                "train_evaluation_permutation": perm_res,
                "elapsed_s": round(time.perf_counter() - t_thr, 2),
            }

            if thr == 2:
                # Save default sparse backbone + components + communities outside Git.
                con.register("_e_out", edges_df)
                con.execute(
                    f"COPY _e_out TO '{(OUT_DIR / 'shared_cp_edges_min2.parquet').as_posix()}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                con.unregister("_e_out")
                con.register("_c_out", comps_df)
                con.execute(
                    f"COPY _c_out TO '{(OUT_DIR / 'components_min2.parquet').as_posix()}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                con.unregister("_c_out")
                con.register("_m_out", louvain["memberships"])
                con.execute(
                    f"COPY _m_out TO '{(OUT_DIR / 'communities_min2.parquet').as_posix()}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                con.unregister("_m_out")

                # Smoke-test bounded bipartite path finder on top shared-CP pair.
                top_pair = edges_df.iloc[0]
                t_p = time.perf_counter()
                path_res = find_bounded_bipartite_paths(
                    con,
                    str(top_pair["account_a"]),
                    str(top_pair["account_b"]),
                    max_hops=4,
                    max_paths=5,
                )
                results["path_finder_smoke"] = {
                    "account_a": str(top_pair["account_a"]),
                    "account_b": str(top_pair["account_b"]),
                    "shared_cp_cnt": int(top_pair["shared_cp_cnt"]),
                    "shortest_hops": path_res["shortest_hops"],
                    "paths_found": len(path_res["paths"]),
                    "truncated": path_res["truncated"],
                    "elapsed_s": round(time.perf_counter() - t_p, 3),
                }
    finally:
        con.close()

    ws, peak = _mem_mb()
    results["total_elapsed_s"] = round(time.perf_counter() - t_total, 2)
    results["rss_mb"] = ws
    results["peak_rss_mb"] = peak

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DONE in {results['total_elapsed_s']}s | peak_rss_mb={peak}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
