"""Behavioural Pattern & Account-Level LOAO Peer Intelligence (Phase 5A).

Extends (without duplicating) `aml.nfpc_features` with:
- Dormancy reactivation counts & monthly burst regime shift.
- New-account activity ramp relative to `account_opening_date`.
- Configurable structuring & transaction-splitting indicators.
- Exact leave-one-account-out (LOAO) peer z-scores over account-level cohorts
  (`product_family x activity_tier x rural_branch` and `branch_code` peers),
  **directly reusing** `_compute_peer_stat_sorted` and `_loao_peer_stat` from
  `aml.peer_features` (zero-copy O(log m) order statistics).

Anti-leakage rules:
- Zero access to `is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`,
  `freeze_date`, `unfreeze_date`, or `account_status`.
- Optional `cutoff_ts` gates all transaction-based pattern metrics.
- Optional `fit_account_ids` ensures validation/test accounts compare strictly
  against training-only peer reference distributions (never contaminating peers).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .peer_features import PeerStat, _compute_peer_stat_sorted, _loao_peer_stat

_US_PER_DAY = 86_400_000_000
_Z_CLIP = 10.0
_MIN_SCALE_DEFAULT = 0.25

DEFAULT_STRUCTURING_BANDS: tuple[tuple[str, float, float], ...] = (
    ("band_40k_50k", 40_000.0, 50_000.0),
    ("band_45k_50k", 45_000.0, 50_000.0),
)

_PEER_METRICS: tuple[tuple[str, float], ...] = (
    ("tx_cnt", 1.0),
    ("distinct_cp_cnt", 1.0),
    ("gross_inflow_amt", 0.5),
    ("pass_through_ratio_window", 0.15),
    ("band_45k_50k_share", 0.10),
    ("first_30d_tx_share", 0.15),
)


def _sql_quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _activity_tier(tx_cnt: np.ndarray) -> np.ndarray:
    c = tx_cnt.astype(np.int64, copy=False)
    out = np.full(len(c), "whale", dtype=object)
    out[c < 500] = "high"
    out[c < 100] = "medium"
    out[c < 20] = "low"
    out[c <= 0] = "zero"
    return out


def build_pattern_features(
    con: duckdb.DuckDBPyConnection,
    tx_source: str = "transactions",
    accounts_view: str = "accounts_safe",
    structuring_bands: tuple[tuple[str, float, float], ...] = DEFAULT_STRUCTURING_BANDS,
    cutoff_ts: str | None = None,
    out_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Compute NFPC behavioural pattern features not already in `nfpc_features`.

    Expects `accounts_view` to expose safe columns:
    `account_id`, `account_opening_date`, `branch_code`, `product_family`, `rural_branch`.
    Strictly never selects `freeze_date`, `unfreeze_date`, or `account_status`.
    """
    for name, lo, hi in structuring_bands:
        if not name.replace("_", "").isalnum() or lo < 0 or hi <= lo:
            raise ValueError(f"Invalid structuring band: {(name, lo, hi)!r}.")

    if cutoff_ts is not None:
        ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
        where_sql = f"WHERE transaction_timestamp <= TIMESTAMP '{ts_str}'"
    else:
        where_sql = ""

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW _pat_tx AS
        SELECT
            transaction_id,
            account_id,
            counterparty_id,
            trim(currency) AS currency,
            transaction_timestamp,
            CAST(transaction_timestamp AS DATE) AS tx_date,
            epoch_us(transaction_timestamp)::BIGINT AS ts_us,
            txn_type,
            amount,
            is_reversal
        FROM {tx_source}
        {where_sql}
        """
    )

    band_exprs = []
    band_outer = []
    for name, lo, hi in structuring_bands:
        band_exprs.append(
            f"sum(CASE WHEN NOT is_reversal AND amount >= {lo} AND amount < {hi} "
            f"THEN 1 ELSE 0 END) AS {name}_cnt"
        )
        band_exprs.append(
            f"avg(CASE WHEN amount >= {lo} AND amount < {hi} THEN 1.0 ELSE 0.0 END) "
            f"FILTER (WHERE NOT is_reversal) AS {name}_share"
        )
        band_outer.append(f"coalesce(st.{name}_cnt, 0) AS {name}_cnt")
        band_outer.append(f"coalesce(st.{name}_share, 0.0) AS {name}_share")

    sql = f"""
    WITH acct_base AS (
        SELECT
            account_id,
            account_opening_date,
            branch_code,
            product_family,
            rural_branch
        FROM {accounts_view}
    ),
    tx_gaps AS (
        SELECT
            account_id,
            tx_date,
            (ts_us - lag(ts_us) OVER (
                PARTITION BY account_id ORDER BY ts_us, transaction_id
            )) / {_US_PER_DAY}.0 AS gap_days
        FROM _pat_tx
    ),
    dorm_agg AS (
        SELECT
            account_id,
            coalesce(sum(CASE WHEN gap_days >= 30.0 THEN 1 ELSE 0 END), 0)
                AS reactivation_count_30d,
            coalesce(sum(CASE WHEN gap_days >= 90.0 THEN 1 ELSE 0 END), 0)
                AS reactivation_count_90d,
            coalesce(max(gap_days), 0.0) AS max_gap_days
        FROM tx_gaps
        GROUP BY 1
    ),
    monthly AS (
        SELECT account_id, strftime(transaction_timestamp, '%Y-%m') AS ym, count(*) AS m_cnt
        FROM _pat_tx
        GROUP BY 1, 2
    ),
    monthly_agg AS (
        SELECT
            account_id,
            count(*) AS active_months,
            max(m_cnt) AS peak_month_tx_cnt,
            quantile_cont(m_cnt, 0.50) AS median_month_tx_cnt,
            sum(m_cnt) AS tot_month_tx_cnt,
            arg_max(m_cnt, ym) AS last_active_month_tx_cnt
        FROM monthly
        GROUP BY 1
    ),
    ramp_agg AS (
        SELECT
            t.account_id,
            min(t.tx_date) AS first_tx_date,
            count(*) AS total_tx_cnt,
            count(DISTINCT t.counterparty_id) AS total_cp_cnt,
            sum(CASE WHEN a.account_opening_date IS NOT NULL
                      AND t.tx_date >= a.account_opening_date
                      AND t.tx_date < a.account_opening_date + INTERVAL 30 DAY
                     THEN 1 ELSE 0 END) AS first_30d_tx_cnt,
            sum(CASE WHEN a.account_opening_date IS NOT NULL
                      AND t.tx_date >= a.account_opening_date
                      AND t.tx_date < a.account_opening_date + INTERVAL 30 DAY
                      AND NOT t.is_reversal
                     THEN t.amount ELSE 0.0 END) AS first_30d_amt_inr,
            count(DISTINCT CASE WHEN a.account_opening_date IS NOT NULL
                                 AND t.tx_date >= a.account_opening_date
                                 AND t.tx_date < a.account_opening_date + INTERVAL 30 DAY
                                THEN t.counterparty_id END) AS first_30d_cp_cnt
        FROM _pat_tx t
        JOIN acct_base a USING (account_id)
        GROUP BY 1
    ),
    amt_freq AS (
        SELECT account_id, currency, round(amount, 2) AS amt_r, count(*) AS f_cnt
        FROM _pat_tx
        WHERE NOT is_reversal
        GROUP BY 1, 2, 3
    ),
    repeat_agg AS (
        SELECT
            account_id,
            sum(CASE WHEN f_cnt >= 3 THEN f_cnt ELSE 0 END)::DOUBLE
                / nullif(sum(f_cnt), 0) AS exact_repeat_amt_share
        FROM amt_freq
        GROUP BY 1
    ),
    split_agg AS (
        SELECT
            account_id,
            count(*) AS same_day_same_cp_multi_debit_cnt
        FROM (
            SELECT account_id, counterparty_id, tx_date, count(*) AS d_cnt
            FROM _pat_tx
            WHERE NOT is_reversal AND txn_type = 'D'
            GROUP BY 1, 2, 3
            HAVING count(*) >= 2
        )
        GROUP BY 1
    ),
    struct_agg AS (
        SELECT
            account_id,
            {", ".join(band_exprs)}
        FROM _pat_tx
        GROUP BY 1
    )
    SELECT
        a.account_id,
        a.branch_code,
        a.product_family,
        a.rural_branch,
        coalesce(r.total_tx_cnt, 0) AS tx_cnt,
        coalesce(r.total_cp_cnt, 0) AS distinct_cp_cnt,

        -- Dormancy & monthly regime shift
        coalesce(d.reactivation_count_30d, 0) AS reactivation_count_30d,
        coalesce(d.reactivation_count_90d, 0) AS reactivation_count_90d,
        coalesce(m.active_months, 0) AS active_months,
        coalesce(m.peak_month_tx_cnt, 0)::DOUBLE
            / (coalesce(m.median_month_tx_cnt, 0.0) + 1.0) AS peak_to_median_monthly_ratio,
        coalesce(m.last_active_month_tx_cnt, 0)::DOUBLE
            / nullif(m.tot_month_tx_cnt, 0) AS last_active_month_share,

        -- New-account ramp relative to account_opening_date
        CASE WHEN a.account_opening_date IS NOT NULL
                  AND r.first_tx_date IS NOT NULL
                  AND r.first_tx_date >= a.account_opening_date
             THEN datediff('day', a.account_opening_date, r.first_tx_date)
             ELSE NULL END AS days_open_to_first_tx,
        coalesce(r.first_30d_tx_cnt, 0) AS first_30d_tx_cnt,
        coalesce(r.first_30d_tx_cnt, 0)::DOUBLE
            / nullif(r.total_tx_cnt, 0) AS first_30d_tx_share,
        coalesce(r.first_30d_amt_inr, 0.0) AS first_30d_amt_inr,
        coalesce(r.first_30d_cp_cnt, 0) AS first_30d_cp_cnt,
        coalesce(r.first_30d_cp_cnt, 0)::DOUBLE
            / nullif(r.total_cp_cnt, 0) AS first_30d_cp_share,

        -- Structuring & splitting indicators (NOT proof of threshold evasion)
        coalesce(rep.exact_repeat_amt_share, 0.0) AS exact_repeat_amt_share,
        coalesce(sp.same_day_same_cp_multi_debit_cnt, 0) AS same_day_same_cp_multi_debit_cnt,
        {", ".join(band_outer)}
    FROM acct_base a
    LEFT JOIN dorm_agg d USING (account_id)
    LEFT JOIN monthly_agg m USING (account_id)
    LEFT JOIN ramp_agg r USING (account_id)
    LEFT JOIN repeat_agg rep USING (account_id)
    LEFT JOIN split_agg sp USING (account_id)
    LEFT JOIN struct_agg st USING (account_id)
    ORDER BY a.account_id
    """

    if out_parquet is not None:
        out = Path(out_parquet)
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({sql}) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD)")
        return con.execute(
            f"SELECT * FROM read_parquet({_sql_quote(out)}) ORDER BY account_id"
        ).df()
    return con.execute(sql).df()


def _build_sorted_cohorts(
    df: pd.DataFrame,
    metric: str,
    group_cols: tuple[str, ...],
    min_scale: float,
) -> tuple[dict[tuple, PeerStat], dict[tuple, np.ndarray], dict[tuple, dict[str, int]]]:
    stats: dict[tuple, PeerStat] = {}
    vals_by_key: dict[tuple, np.ndarray] = {}
    idx_by_key: dict[tuple, dict[str, int]] = {}

    work = df[["account_id", *group_cols, metric]].copy()
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work[np.isfinite(work[metric].to_numpy(dtype=np.float64))]
    if work.empty:
        return stats, vals_by_key, idx_by_key

    # Use log1p on heavy-tailed positive count/amount metrics for robust MAD z-scores.
    if metric in ("tx_cnt", "distinct_cp_cnt", "gross_inflow_amt"):
        work["_v"] = np.log1p(np.maximum(work[metric].to_numpy(dtype=np.float64), 0.0))
    else:
        work["_v"] = work[metric].to_numpy(dtype=np.float64)

    for key_raw, grp in work.groupby(list(group_cols), sort=True, dropna=False):
        key = key_raw if isinstance(key_raw, tuple) else (key_raw,)
        g_sorted = grp.sort_values(["_v", "account_id"], kind="mergesort")
        s_vals = g_sorted["_v"].to_numpy(dtype=np.float64)
        accts = g_sorted["account_id"].astype(str).to_numpy()
        stats[key] = _compute_peer_stat_sorted(s_vals, min_scale=min_scale)
        vals_by_key[key] = s_vals
        idx_by_key[key] = {aid: i for i, aid in enumerate(accts)}
    return stats, vals_by_key, idx_by_key


def compute_account_loao_peers(
    accounts_df: pd.DataFrame,
    fit_account_ids: set[str] | None = None,
    min_peer_size: int = 20,
    branch_min_peer_size: int = 10,
) -> pd.DataFrame:
    """Compute exact LOAO account-level peer z-scores reusing `peer_features` math.

    Hierarchy:
    - Product/activity peer cohort:
      `(product_family, activity_tier, rural_branch)` -> `(product_family, activity_tier)`
      -> `("ALL", activity_tier)` -> `("ALL", "ALL")`.
    - Branch peer comparison for `tx_cnt` & `distinct_cp_cnt`:
      `branch_code` (if `>= branch_min_peer_size` OTHER accounts remain after LOAO)
      -> `(rural_branch, product_family)` -> `"ALL"`.

    If `fit_account_ids` is provided, peer reference distributions are built strictly
    from those accounts (e.g., training fold only); accounts present in `fit_account_ids`
    always undergo exact leave-one-account-out self-exclusion.
    """
    if min_peer_size < 1 or branch_min_peer_size < 1:
        raise ValueError("min_peer_size and branch_min_peer_size must be >= 1.")
    if accounts_df.empty:
        return pd.DataFrame(columns=["account_id"])

    df = accounts_df.copy()
    df["account_id"] = df["account_id"].astype(str)
    df["currency"] = df["currency"].fillna("INR").astype(str).str.strip().str.upper() \
        if "currency" in df.columns else "INR"
    df["product_family"] = df["product_family"].fillna("UNKNOWN").astype(str)
    df["rural_branch"] = df["rural_branch"].fillna("UNKNOWN").astype(str)
    df["branch_code"] = df["branch_code"].fillna(-1).astype(str)
    df["activity_tier"] = _activity_tier(df["tx_cnt"].fillna(0).to_numpy(dtype=np.float64))
    df["_all"] = "ALL"

    fit_mask = (
        df["account_id"].isin(fit_account_ids)
        if fit_account_ids is not None
        else pd.Series(True, index=df.index)
    )
    fit_df = df.loc[fit_mask]
    out = pd.DataFrame({"account_id": df["account_id"].to_numpy()})

    def score_with_levels(
        metric: str,
        min_scale: float,
        levels: list[tuple[str, ...]],
        min_n: int,
        out_col: str,
        meta_col: str | None = None,
    ) -> None:
        if metric not in df.columns:
            return
        level_tables = [
            _build_sorted_cohorts(fit_df, metric, cols, min_scale) for cols in levels
        ]
        raw = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=np.float64)
        vals = (
            np.log1p(np.maximum(raw, 0.0))
            if metric in ("tx_cnt", "distinct_cp_cnt", "gross_inflow_amt")
            else raw
        )
        accts = df["account_id"].to_numpy()
        z_out = np.zeros(len(df), dtype=np.float32)
        level_used = np.full(len(df), "none", dtype=object)

        col_arrays = {c: df[c].to_numpy() for cols in levels for c in cols}
        level_key_cols = [cols for cols in levels]
        for i in range(len(df)):
            if not np.isfinite(vals[i]):
                continue
            aid = accts[i]
            for lvl_idx, cols in enumerate(level_key_cols):
                key = tuple(col_arrays[c][i] for c in cols)
                stats_d, vals_d, idx_d = level_tables[lvl_idx]
                base_stat = stats_d.get(key)
                if base_stat is None:
                    continue
                pos = idx_d[key].get(aid)
                if pos is not None:
                    eff_n = base_stat.count - 1
                    if eff_n < min_n:
                        continue
                    stat = _loao_peer_stat(vals_d[key], pos, min_scale=min_scale)
                else:
                    if base_stat.count < min_n:
                        continue
                    stat = base_stat
                z = (float(vals[i]) - stat.median) / stat.scale
                z_out[i] = float(np.clip(z, -_Z_CLIP, _Z_CLIP))
                level_used[i] = "+".join(cols)
                break

        out[out_col] = z_out
        if meta_col is not None:
            out[meta_col] = level_used

    peer_levels = [
        ("currency", "product_family", "activity_tier", "rural_branch"),
        ("currency", "product_family", "activity_tier"),
        ("currency", "activity_tier"),
        ("currency", "_all"),
    ]
    for metric, min_scale in _PEER_METRICS:
        score_with_levels(
            metric=metric,
            min_scale=min_scale,
            levels=peer_levels,
            min_n=min_peer_size,
            out_col=f"{metric}_peer_z",
        )

    branch_levels = [
        ("currency", "branch_code"),
        ("currency", "rural_branch", "product_family"),
        ("currency", "_all"),
    ]
    score_with_levels(
        metric="tx_cnt",
        min_scale=1.0,
        levels=branch_levels,
        min_n=branch_min_peer_size,
        out_col="tx_cnt_branch_z",
        meta_col="branch_peer_level",
    )
    score_with_levels(
        metric="distinct_cp_cnt",
        min_scale=1.0,
        levels=branch_levels,
        min_n=branch_min_peer_size,
        out_col="distinct_cp_branch_z",
    )
    return out
