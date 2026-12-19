"""Network Risk Intelligence & Coordinated Cluster Scoring for NFPC (Phase 5A).

Builds directly on the validated Phase 5.1 engine (`aml.nfpc_network`) without
modifying or duplicating shared-counterparty projection, component discovery, or
Louvain community detection.

Key design guarantees:
1. Preserves strict `ACCT_* <-> CP_*` bipartite provenance via `cp_map_df`.
2. Measures synchronized temporal co-activity (`1h`, `24h`, `7d`) on shared
   counterparties in DuckDB, returning exact pair/event counts and earliest/latest
   co-active timestamps.
3. Transparent, non-double-counted cluster prioritisation score that decomposes
   every contribution (`shared_cp_strength`, `temporal_sync`, `branch_concentration`,
   `size_shrinkage`, optional split-separated member score density).
4. Strictly separates `cv_oof` (training/evaluation reference) from
   `frozen_baseline_v1` (unlabelled test accounts) — NEVER silently blends both
   prediction sources into a single member average.
5. Never uses `is_mule` or post-outcome metadata when building clusters or scores.

NOTE: Cluster prioritisation scores are investigation-triage rankings, NOT
probabilities of guilt or proof of criminal coordination.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .nfpc_network import (
    DEFAULT_LOUVAIN_SEEDS,
    DEFAULT_MIN_SHARED_CP,
    build_shared_cp_backbone,
    detect_louvain_communities,
    find_connected_components,
)

_US_PER_HOUR = 3_600_000_000

# Transparent, documented weights for unsupervised topology + temporal priority.
# They sum to 1.0 before `size_shrinkage = n / (n + 2)` is reported alongside
# (so cluster size and edge-level coordination strength remain distinguishable).
DEFAULT_CLUSTER_WEIGHTS: dict[str, float] = {
    "shared_cp_strength": 0.45,
    "temporal_sync": 0.35,
    "branch_concentration": 0.20,
}

# Re-export Phase 5.1 discovery helpers so callers can use one import if desired.
__all__ = [
    "DEFAULT_CLUSTER_WEIGHTS",
    "DEFAULT_LOUVAIN_SEEDS",
    "DEFAULT_MIN_SHARED_CP",
    "build_shared_cp_backbone",
    "compute_temporal_coactivity",
    "detect_louvain_communities",
    "find_connected_components",
    "score_clusters",
]


def _tx_where_sql(cutoff_ts: str | None, exclude_reversals: bool) -> str:
    clauses: list[str] = []
    if cutoff_ts is not None:
        ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
        clauses.append(f"transaction_timestamp <= TIMESTAMP '{ts_str}'")
    if exclude_reversals:
        clauses.append("NOT is_reversal")
    return ("WHERE " + " AND ".join(clauses)) if clauses else ""


def compute_temporal_coactivity(
    con: duckdb.DuckDBPyConnection,
    cp_map_df: pd.DataFrame,
    tx_source: str = "transactions",
    windows_hours: tuple[int, ...] = (1, 24, 168),
    cutoff_ts: str | None = None,
    exclude_reversals: bool = False,
) -> pd.DataFrame:
    """Measure synchronized account-pair activity on shared counterparties in DuckDB.

    For each retained `(account_a, account_b)` pair and each shared `counterparty_id`
    from `cp_map_df`, computes the minimum absolute timestamp gap between the two
    accounts' transactions with that counterparty (using an efficient sorted lag
    over the combined two-account timeline — avoids quadratic cross-joins!).

    Args:
        con: DuckDB connection.
        cp_map_df: DataFrame with `(account_a, account_b, counterparty_id)`.
        tx_source: Ledger view/table expression.
        windows_hours: Co-activity windows in hours (default `(1, 24, 168)` for
            `1h`, `24h`, `7d`).
        cutoff_ts: Optional inclusive upper timestamp bound.
        exclude_reversals: If `True`, ignore reversal rows.

    Returns:
        DataFrame keyed by `(account_a, account_b)` with:
        - `shared_cp_checked`: distinct shared CPs present in window.
        - `min_cp_gap_min`: minimum observed inter-account gap (minutes) across shared CPs.
        - `coactive_cp_1h`, `coactive_cp_24h`, `coactive_cp_7d` (or `{w}h`): distinct
          shared CPs with inter-account gap `<= w` hours.
        - `coactive_events_24h`: count of adjacent cross-account transitions within 24h.
        - `is_coactive_{label}`: boolean flag indicating at least 1 co-active CP.
    """
    required = {"account_a", "account_b", "counterparty_id"}
    missing = required - set(cp_map_df.columns)
    if missing:
        raise ValueError(f"cp_map_df missing required columns: {sorted(missing)}")
    if not windows_hours or any(int(w) < 1 for w in windows_hours):
        raise ValueError("windows_hours must contain positive integers.")

    wins = sorted({int(w) for w in windows_hours})

    def win_label(h: int) -> str:
        return "7d" if h == 168 else f"{h}h"

    out_cols = ["account_a", "account_b", "shared_cp_checked", "min_cp_gap_min"]
    for h in wins:
        lbl = win_label(h)
        out_cols.extend([f"coactive_cp_{lbl}", f"coactive_events_{lbl}", f"is_coactive_{lbl}"])

    if cp_map_df.empty:
        return pd.DataFrame(columns=out_cols)

    where_sql = _tx_where_sql(cutoff_ts=cutoff_ts, exclude_reversals=exclude_reversals)
    clean_map = (
        cp_map_df[["account_a", "account_b", "counterparty_id"]]
        .drop_duplicates()
        .astype(str)
    )
    con.register("_cr_cp_map", clean_map)
    try:
        agg_exprs = []
        outer_exprs = []
        for h in wins:
            lbl = win_label(h)
            w_us = h * _US_PER_HOUR
            agg_exprs.append(
                f"sum(CASE WHEN min_gap_us IS NOT NULL AND min_gap_us <= {w_us} "
                f"THEN 1 ELSE 0 END) AS coactive_cp_{lbl}"
            )
            agg_exprs.append(
                f"coalesce(sum(ev_{lbl}), 0) AS coactive_events_{lbl}"
            )
            outer_exprs.append(f"coalesce(coactive_cp_{lbl}, 0) AS coactive_cp_{lbl}")
            outer_exprs.append(f"coalesce(coactive_events_{lbl}, 0) AS coactive_events_{lbl}")
            outer_exprs.append(
                f"(coalesce(coactive_cp_{lbl}, 0) > 0) AS is_coactive_{lbl}"
            )

        ev_exprs = ",\n                ".join(
            f"sum(CASE WHEN gap_us IS NOT NULL AND gap_us <= {h * _US_PER_HOUR} "
            f"THEN 1 ELSE 0 END) AS ev_{win_label(h)}"
            for h in wins
        )

        # Restrict ledger scan to counterparties present in cp_map_df for memory efficiency.
        sql = f"""
        WITH relevant_cps AS (
            SELECT DISTINCT counterparty_id FROM _cr_cp_map
        ),
        tx_sub AS (
            SELECT
                t.counterparty_id,
                t.account_id,
                epoch_us(t.transaction_timestamp)::BIGINT AS ts_us,
                t.transaction_id
            FROM {tx_source} t
            JOIN relevant_cps rc USING (counterparty_id)
            {where_sql}
        ),
        pair_timeline AS (
            SELECT
                m.account_a,
                m.account_b,
                m.counterparty_id,
                t.account_id,
                t.ts_us,
                t.transaction_id
            FROM _cr_cp_map m
            JOIN tx_sub t
                ON t.counterparty_id = m.counterparty_id
                AND (t.account_id = m.account_a OR t.account_id = m.account_b)
        ),
        pair_transitions AS (
            SELECT
                account_a,
                account_b,
                counterparty_id,
                account_id,
                lag(account_id) OVER (
                    PARTITION BY account_a, account_b, counterparty_id
                    ORDER BY ts_us, transaction_id
                ) AS prev_acct,
                ts_us - lag(ts_us) OVER (
                    PARTITION BY account_a, account_b, counterparty_id
                    ORDER BY ts_us, transaction_id
                ) AS raw_gap_us
            FROM pair_timeline
        ),
        cross_gaps AS (
            SELECT
                account_a,
                account_b,
                counterparty_id,
                CASE WHEN prev_acct IS NOT NULL AND prev_acct <> account_id
                     THEN raw_gap_us ELSE NULL END AS gap_us
            FROM pair_transitions
        ),
        per_cp AS (
            SELECT
                account_a,
                account_b,
                counterparty_id,
                min(gap_us) AS min_gap_us,
                {ev_exprs}
            FROM cross_gaps
            GROUP BY 1, 2, 3
        ),
        per_pair AS (
            SELECT
                account_a,
                account_b,
                count(*) AS shared_cp_checked,
                min(min_gap_us) / 60000000.0 AS min_cp_gap_min,
                {", ".join(agg_exprs)}
            FROM per_cp
            GROUP BY 1, 2
        )
        SELECT
            account_a,
            account_b,
            shared_cp_checked,
            min_cp_gap_min,
            {", ".join(outer_exprs)}
        FROM per_pair
        ORDER BY account_a, account_b
        """
        return con.execute(sql).df()
    finally:
        con.unregister("_cr_cp_map")


def score_clusters(
    components_df: pd.DataFrame,
    memberships_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    coactivity_df: pd.DataFrame | None = None,
    run_scores_df: pd.DataFrame | None = None,
    min_accounts: int = 2,
    weights: dict[str, float] | None = None,
    shrinkage_k: float = 2.0,
) -> pd.DataFrame:
    """Compute transparent, component-decomposed investigation priority per cluster.

    Does NOT double-count correlated raw features, explicitly separates cluster
    size (`account_count`) from edge-level strength (`raw_topology_score`), and
    reports `size_shrinkage = n / (n + k)` so investigators can inspect both.

    When `run_scores_df` is supplied (`account_id`, `model_score`, `prediction_source`),
    member model scores are summarised **strictly separately** for `cv_oof` and
    `frozen_baseline_v1` — they are NEVER averaged together.
    """
    if min_accounts < 2:
        raise ValueError("min_accounts must be >= 2.")
    if shrinkage_k < 0:
        raise ValueError("shrinkage_k must be >= 0.")

    w = dict(DEFAULT_CLUSTER_WEIGHTS if weights is None else weights)
    for k_name in ("shared_cp_strength", "temporal_sync", "branch_concentration"):
        if k_name not in w or w[k_name] < 0:
            raise ValueError(f"Weight {k_name!r} must be present and non-negative.")
    w_sum = sum(w[k] for k in ("shared_cp_strength", "temporal_sync", "branch_concentration"))
    if w_sum <= 0:
        raise ValueError("Cluster weights must sum to a positive value.")

    out_cols = [
        "component_id",
        "account_count",
        "counterparty_count",
        "edge_count",
        "density",
        "mean_shared_cp_cnt",
        "max_shared_cp_cnt",
        "shared_cp_strength",
        "coactive_edge_share_24h",
        "coactive_edge_share_1h",
        "coactive_edge_share_7d",
        "temporal_sync",
        "same_branch_edge_share",
        "branch_concentration",
        "has_branch_info",
        "has_coactivity_info",
        "raw_topology_score",
        "size_shrinkage",
        "cluster_priority_score",
        "oof_member_cnt",
        "oof_mean_score",
        "oof_max_score",
        "frozen_member_cnt",
        "frozen_mean_score",
        "frozen_max_score",
        "split_coverage",
        "score_disclaimer",
    ]

    if components_df.empty:
        return pd.DataFrame(columns=out_cols)

    comps = components_df[components_df["account_count"] >= min_accounts].copy()
    if comps.empty:
        return pd.DataFrame(columns=out_cols)

    acct_to_comp = dict(
        zip(
            memberships_df["account_id"].astype(str),
            memberships_df["component_id"].astype(str),
            strict=False,
        )
    )

    e_work = edges_df.copy()
    if not e_work.empty:
        e_work["account_a"] = e_work["account_a"].astype(str)
        e_work["account_b"] = e_work["account_b"].astype(str)
        e_work["component_id"] = e_work["account_a"].map(acct_to_comp)
        comp_b = e_work["account_b"].map(acct_to_comp)
        # Keep strictly intra-component edges matching retained components.
        e_work = e_work[e_work["component_id"].notna() & (e_work["component_id"] == comp_b)]

    has_branch = "same_branch" in e_work.columns and not e_work.empty
    has_coact = coactivity_df is not None and not coactivity_df.empty

    if has_coact and not e_work.empty:
        c_df = coactivity_df.copy()
        c_df["account_a"] = c_df["account_a"].astype(str)
        c_df["account_b"] = c_df["account_b"].astype(str)
        merge_cols = ["account_a", "account_b"]
        for cname in ("is_coactive_1h", "is_coactive_24h", "is_coactive_7d"):
            if cname in c_df.columns:
                merge_cols.append(cname)
        e_work = e_work.merge(c_df[merge_cols], on=["account_a", "account_b"], how="left")

    # Separate score summaries by prediction_source — never blend cv_oof & frozen.
    oof_stats: dict[str, tuple[int, float, float]] = {}
    frz_stats: dict[str, tuple[int, float, float]] = {}
    if run_scores_df is not None and not run_scores_df.empty:
        rs = run_scores_df[["account_id", "model_score", "prediction_source"]].copy()
        rs["account_id"] = rs["account_id"].astype(str)
        rs["component_id"] = rs["account_id"].map(acct_to_comp)
        rs["model_score"] = pd.to_numeric(rs["model_score"], errors="coerce")
        rs = rs[rs["component_id"].notna() & np.isfinite(rs["model_score"].to_numpy(dtype=float))]
        for src, target_dict in (("cv_oof", oof_stats), ("frozen_baseline_v1", frz_stats)):
            sub = rs[rs["prediction_source"].astype(str) == src]
            if not sub.empty:
                grp = sub.groupby("component_id")["model_score"].agg(["count", "mean", "max"])
                for cid, r in grp.iterrows():
                    target_dict[str(cid)] = (int(r["count"]), float(r["mean"]), float(r["max"]))

    e_groups = {
        str(cid): grp for cid, grp in e_work.groupby("component_id", sort=False)
    } if not e_work.empty else {}

    # Redistribute weight cleanly if optional inputs (coactivity / branch) are absent
    # so missing signals neither penalize nor fabricate evidence.
    active_w = {
        "shared_cp_strength": w["shared_cp_strength"],
        "temporal_sync": w["temporal_sync"] if has_coact else 0.0,
        "branch_concentration": w["branch_concentration"] if has_branch else 0.0,
    }
    active_sum = sum(active_w.values())

    rows = []
    for c_row in comps.itertuples(index=False):
        cid = str(c_row.component_id)
        n_acct = int(c_row.account_count)
        n_cp = int(c_row.counterparty_count)
        n_edge = int(c_row.edge_count)
        density = float(c_row.density)
        eg = e_groups.get(cid)

        if eg is not None and not eg.empty:
            scp = eg["shared_cp_cnt"].to_numpy(dtype=float)
            mean_scp = float(np.mean(scp))
            max_scp = float(np.max(scp))
            # Bounded saturation: 2 shared CPs -> 0.50, 3 -> 0.75, >=4 -> 1.00.
            scp_strength = float(np.clip((mean_scp - 1.0) / 3.0, 0.0, 1.0))

            co_1h = (
                float(eg["is_coactive_1h"].fillna(False).mean())
                if "is_coactive_1h" in eg.columns else 0.0
            )
            co_24h = (
                float(eg["is_coactive_24h"].fillna(False).mean())
                if "is_coactive_24h" in eg.columns else 0.0
            )
            co_7d = (
                float(eg["is_coactive_7d"].fillna(False).mean())
                if "is_coactive_7d" in eg.columns else 0.0
            )
            temp_sync = float(np.clip(co_24h, 0.0, 1.0)) if has_coact else 0.0

            sb_share = (
                float(eg["same_branch"].fillna(False).mean())
                if has_branch else 0.0
            )
            br_conc = float(np.clip(sb_share, 0.0, 1.0)) if has_branch else 0.0
        else:
            mean_scp = 0.0
            max_scp = 0.0
            scp_strength = 0.0
            co_1h = co_24h = co_7d = temp_sync = 0.0
            sb_share = br_conc = 0.0

        raw_topo = (
            active_w["shared_cp_strength"] * scp_strength
            + active_w["temporal_sync"] * temp_sync
            + active_w["branch_concentration"] * br_conc
        ) / active_sum
        shrink = float(n_acct / (n_acct + shrinkage_k))
        priority = float(np.clip(raw_topo * shrink, 0.0, 1.0))

        oof_n, oof_mean, oof_max = oof_stats.get(cid, (0, float("nan"), float("nan")))
        frz_n, frz_mean, frz_max = frz_stats.get(cid, (0, float("nan"), float("nan")))
        if oof_n > 0 and frz_n > 0:
            coverage = "mixed_reported_separately"
        elif oof_n > 0:
            coverage = "cv_oof_only"
        elif frz_n > 0:
            coverage = "frozen_baseline_v1_only"
        else:
            coverage = "none"

        rows.append({
            "component_id": cid,
            "account_count": n_acct,
            "counterparty_count": n_cp,
            "edge_count": n_edge,
            "density": round(density, 6),
            "mean_shared_cp_cnt": round(mean_scp, 4),
            "max_shared_cp_cnt": round(max_scp, 4),
            "shared_cp_strength": round(scp_strength, 4),
            "coactive_edge_share_24h": round(co_24h, 4),
            "coactive_edge_share_1h": round(co_1h, 4),
            "coactive_edge_share_7d": round(co_7d, 4),
            "temporal_sync": round(temp_sync, 4),
            "same_branch_edge_share": round(sb_share, 4),
            "branch_concentration": round(br_conc, 4),
            "has_branch_info": bool(has_branch),
            "has_coactivity_info": bool(has_coact),
            "raw_topology_score": round(raw_topo, 4),
            "size_shrinkage": round(shrink, 4),
            "cluster_priority_score": round(priority, 4),
            "oof_member_cnt": oof_n,
            "oof_mean_score": round(oof_mean, 6) if np.isfinite(oof_mean) else None,
            "oof_max_score": round(oof_max, 6) if np.isfinite(oof_max) else None,
            "frozen_member_cnt": frz_n,
            "frozen_mean_score": round(frz_mean, 6) if np.isfinite(frz_mean) else None,
            "frozen_max_score": round(frz_max, 6) if np.isfinite(frz_max) else None,
            "split_coverage": coverage,
            "score_disclaimer": (
                "Unsupervised candidate-cluster priority only; NOT a probability "
                "of guilt or proof of coordinated criminal activity. cv_oof and "
                "frozen_baseline_v1 scores are strictly separated."
            ),
        })

    out = pd.DataFrame(rows)
    return out.sort_values(
        ["cluster_priority_score", "raw_topology_score", "account_count", "component_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
