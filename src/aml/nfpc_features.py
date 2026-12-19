"""Out-of-core DuckDB account-level feature engineering for NFPC Phase 1.

Computes leakage-free, single-currency (`INR`) account-level features directly
over the 7.4M-row NFPC transaction stream without loading raw transactions into
pandas or building a full NetworkX multigraph.

Guarantees:
- Preserves all accounts from `accounts_safe` via `LEFT JOIN`, including
  zero-transaction accounts (`has_tx = 0`).
- Separates gross positive flows from negative reversal rows (`is_reversal`).
- Treats `counterparty_id` (`CP_*`) strictly as a bipartite counterparty node,
  never as a bank account ID.
- Quarantines `freeze_date`, `unfreeze_date`, `account_status`,
  `mule_flag_date`, `alert_reason`, and `flagged_by_branch`, verified by
  `assert_no_leaky_columns()` before returning.
- Never joins `train_targets` (`is_mule`); callers attach labels separately.
- Optional `last_mobile_update_date`-derived flag is disabled by default
  (`include_mobile_update=False`) until H1-2025 coverage causality is verified.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .nfpc_data import assert_no_leaky_columns

_US_PER_DAY = 86_400_000_000
_US_7D = 7 * _US_PER_DAY
_US_30D = 30 * _US_PER_DAY
_US_90D = 90 * _US_PER_DAY
_MAX_CP_DEGREE_FOR_2HOP = 500

# Categorical static columns preserved for downstream encoding / inspection.
NFPC_CATEGORICAL_COLS: tuple[str, ...] = (
    "product_family",
    "nomination_flag",
    "cheque_allowed",
    "cheque_availed",
    "kyc_compliant",
    "rural_branch",
    "pan_available",
    "aadhaar_available",
    "passport_available",
    "mobile_banking_flag",
    "internet_banking_flag",
    "atm_card_flag",
    "demat_flag",
    "credit_card_flag",
    "fastag_flag",
)

# Metadata / audit columns (not numeric model inputs).
NFPC_ID_COLS: tuple[str, ...] = (
    "account_id",
    "customer_id",
    "currency",
    "as_of_date",
)


def _sql_quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _build_tx_filter(cutoff_ts: str | None) -> tuple[str, str]:
    if cutoff_ts is None:
        return "", "(SELECT max(transaction_timestamp)::DATE FROM transactions)"
    ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"WHERE transaction_timestamp <= TIMESTAMP '{ts_str}'",
        f"DATE '{ts_str[:10]}'",
    )


def build_nfpc_account_features(
    con: duckdb.DuckDBPyConnection,
    cutoff_ts: str | None = None,
    include_mobile_update: bool = False,
    out_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Build the leakage-free account-level NFPC feature table in DuckDB.

    Args:
        con: DuckDB connection with NFPC views registered via `register_nfpc_views()`.
        cutoff_ts: Optional upper timestamp bound (`transaction_timestamp <= cutoff_ts`).
            When `None`, uses all transactions and derives `as_of_date` from max timestamp.
        include_mobile_update: Opt-in flag for `has_mobile_update` (`last_mobile_update_date`
            is only populated in H1 2025, so disabled by default pending causality review).
        out_parquet: Optional path to persist the resulting account table as ZSTD Parquet.

    Returns:
        DataFrame with one row per account in `accounts_safe`, sorted by `account_id`,
        without `is_mule` or any quarantined leaky columns.
    """
    where_tx, as_of_sql = _build_tx_filter(cutoff_ts)

    # Materialise filtered transactions view so all CTEs share one timestamp bound.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW _nfpc_tx_scope AS
        SELECT
            transaction_id,
            account_id,
            transaction_timestamp,
            epoch_us(transaction_timestamp)::BIGINT AS ts_us,
            mcc_code,
            channel,
            amount,
            txn_type,
            counterparty_id,
            is_reversal,
            abs_amount,
            signed_amount
        FROM transactions
        {where_tx}
        """
    )

    mobile_select = (
        "CASE WHEN a.last_mobile_update_date IS NOT NULL "
        "AND a.last_mobile_update_date <= meta.as_of_date THEN 1 ELSE 0 END "
        "AS has_mobile_update,"
        if include_mobile_update
        else ""
    )

    # Out-of-core DuckDB aggregation: each CTE reduces 7.4M rows to <= 40k account rows.
    query = f"""
    WITH meta AS (
        SELECT coalesce({as_of_sql}, DATE '2025-07-11') AS as_of_date
    ),
    base_agg AS (
        SELECT
            account_id,
            count(*) AS tx_cnt,
            sum(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) AS debit_cnt,
            sum(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) AS credit_cnt,
            count(DISTINCT CAST(transaction_timestamp AS DATE)) AS active_days,
            min(transaction_timestamp) AS first_tx_ts,
            max(transaction_timestamp) AS last_tx_ts,
            (epoch_us(max(transaction_timestamp)) - epoch_us(min(transaction_timestamp)))
                / {_US_PER_DAY}.0 AS span_days,
            sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_credit_inr,
            sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_debit_inr,
            sum(CASE WHEN txn_type = 'C' THEN amount ELSE 0.0 END) AS net_credit_inr,
            sum(CASE WHEN txn_type = 'D' THEN amount ELSE 0.0 END) AS net_debit_inr,
            sum(signed_amount) AS net_cashflow_inr,
            sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS reversal_cnt,
            sum(CASE WHEN is_reversal AND txn_type = 'C' THEN 1 ELSE 0 END)
                AS reversal_credit_cnt,
            sum(CASE WHEN is_reversal AND txn_type = 'D' THEN 1 ELSE 0 END)
                AS reversal_debit_cnt,
            sum(CASE WHEN is_reversal THEN abs_amount ELSE 0.0 END) AS reversal_abs_amt_inr,
            avg(CASE WHEN NOT is_reversal THEN amount END) AS amt_mean_inr,
            stddev_samp(CASE WHEN NOT is_reversal THEN amount END) AS amt_std_inr,
            quantile_cont(CASE WHEN NOT is_reversal THEN amount END, 0.25) AS amt_p25_inr,
            quantile_cont(CASE WHEN NOT is_reversal THEN amount END, 0.50) AS amt_median_inr,
            quantile_cont(CASE WHEN NOT is_reversal THEN amount END, 0.75) AS amt_p75_inr,
            quantile_cont(CASE WHEN NOT is_reversal THEN amount END, 0.95) AS amt_p95_inr,
            max(CASE WHEN NOT is_reversal THEN amount END) AS amt_max_inr,
            min(CASE WHEN NOT is_reversal THEN amount END) AS amt_min_inr,
            avg(CASE WHEN amount >= 1000
                     AND mod(CAST(round(amount * 100) AS BIGINT), 100000) = 0
                     THEN 1.0 ELSE 0.0 END) FILTER (WHERE NOT is_reversal) AS round_1k_share,
            avg(CASE WHEN amount >= 5000
                     AND mod(CAST(round(amount * 100) AS BIGINT), 500000) = 0
                     THEN 1.0 ELSE 0.0 END) FILTER (WHERE NOT is_reversal) AS round_5k_share,
            avg(CASE WHEN amount >= 10000
                     AND mod(CAST(round(amount * 100) AS BIGINT), 1000000) = 0
                     THEN 1.0 ELSE 0.0 END) FILTER (WHERE NOT is_reversal) AS round_10k_share,
            avg(CASE WHEN amount >= 40000 AND amount < 50000
                     THEN 1.0 ELSE 0.0 END) FILTER (WHERE NOT is_reversal)
                AS near_50k_structuring_share,
            avg(CASE WHEN extract('hour' FROM transaction_timestamp) < 6
                     THEN 1.0 ELSE 0.0 END) AS night_tx_share,
            avg(CASE WHEN extract('dow' FROM transaction_timestamp) IN (0, 6)
                     THEN 1.0 ELSE 0.0 END) AS weekend_tx_share,
            avg(CASE WHEN extract('day' FROM transaction_timestamp) >= 28
                       OR extract('day' FROM transaction_timestamp) <= 3
                     THEN 1.0 ELSE 0.0 END) AS month_end_boundary_share,
            count(DISTINCT channel) AS distinct_channels,
            count(DISTINCT mcc_code) AS distinct_mccs,
            avg(CASE WHEN channel IN ('UPC', 'UPD') THEN 1.0 ELSE 0.0 END) AS upi_tx_share,
            count(DISTINCT counterparty_id) AS distinct_cp_cnt,
            count(DISTINCT CASE WHEN txn_type = 'C' THEN counterparty_id END)
                AS distinct_credit_cp_cnt,
            count(DISTINCT CASE WHEN txn_type = 'D' THEN counterparty_id END)
                AS distinct_debit_cp_cnt
        FROM _nfpc_tx_scope
        GROUP BY account_id
    ),
    ts_ties AS (
        SELECT
            account_id,
            sum(c) AS same_ts_tie_cnt
        FROM (
            SELECT account_id, transaction_timestamp, count(*) AS c
            FROM _nfpc_tx_scope
            GROUP BY 1, 2
            HAVING count(*) > 1
        )
        GROUP BY account_id
    ),
    win_events AS (
        SELECT
            account_id,
            txn_type,
            is_reversal,
            amount,
            (ts_us - lag(ts_us) OVER (
                PARTITION BY account_id ORDER BY ts_us, transaction_id
            )) / {_US_PER_DAY}.0 AS gap_days,
            count(*) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_PER_DAY - 1} PRECEDING AND CURRENT ROW
            ) AS tx_1d,
            count(*) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_7D - 1} PRECEDING AND CURRENT ROW
            ) AS tx_7d,
            count(*) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_30D - 1} PRECEDING AND CURRENT ROW
            ) AS tx_30d,
            count(*) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_90D - 1} PRECEDING AND CURRENT ROW
            ) AS tx_90d,
            count(*) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN CURRENT ROW AND {_US_7D - 1} FOLLOWING
            ) AS fwd_tx_7d,
            sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_PER_DAY - 1} PRECEDING AND CURRENT ROW
            ) AS credit_1d_inr,
            sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_PER_DAY - 1} PRECEDING AND CURRENT ROW
            ) AS debit_1d_inr,
            sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END) OVER (
                PARTITION BY account_id ORDER BY ts_us
                RANGE BETWEEN {_US_PER_DAY} PRECEDING AND 1 PRECEDING
            ) AS prior_credit_24h_inr
        FROM _nfpc_tx_scope
    ),
    win_agg AS (
        SELECT
            account_id,
            max(tx_1d) AS max_tx_1d,
            max(tx_7d) AS max_tx_7d,
            max(tx_30d) AS max_tx_30d,
            max(tx_90d) AS max_tx_90d,
            max(credit_1d_inr) AS max_credit_1d_inr,
            max(debit_1d_inr) AS max_debit_1d_inr,
            max(gap_days) AS max_gap_days,
            avg(gap_days) AS mean_gap_days,
            quantile_cont(gap_days, 0.95) AS p95_gap_days,
            sum(CASE WHEN gap_days >= 30.0 THEN 1 ELSE 0 END) AS gaps_gt_30d_cnt,
            sum(CASE WHEN gap_days >= 90.0 THEN 1 ELSE 0 END) AS gaps_gt_90d_cnt,
            coalesce(max(CASE WHEN gap_days >= 30.0 THEN fwd_tx_7d END), 0)
                AS post_dormancy_30d_max_tx_7d,
            coalesce(max(CASE WHEN gap_days >= 90.0 THEN fwd_tx_7d END), 0)
                AS post_dormancy_90d_max_tx_7d,
            sum(CASE
                WHEN txn_type = 'D' AND NOT is_reversal
                 AND coalesce(prior_credit_24h_inr, 0.0) > 0.0
                 AND amount >= 0.7 * prior_credit_24h_inr
                 AND amount <= 1.3 * prior_credit_24h_inr
                THEN 1 ELSE 0
            END) AS rapid_pass_through_cnt
        FROM win_events
        GROUP BY account_id
    ),
    cp_per_acct AS (
        SELECT
            account_id,
            counterparty_id,
            count(*) AS cp_tx_cnt,
            sum(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) AS cp_c_cnt,
            sum(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) AS cp_d_cnt
        FROM _nfpc_tx_scope
        GROUP BY account_id, counterparty_id
    ),
    cp_global AS (
        SELECT
            counterparty_id,
            count(*) AS cp_acct_degree
        FROM cp_per_acct
        GROUP BY counterparty_id
    ),
    cp_conc AS (
        SELECT
            p.account_id,
            max(p.cp_tx_cnt)::DOUBLE / nullif(sum(p.cp_tx_cnt), 0) AS top1_cp_share,
            sum(power(p.cp_tx_cnt::DOUBLE / nullif(t.tot_tx, 0), 2)) AS cp_hhi,
            sum(CASE WHEN p.cp_c_cnt > 0 AND p.cp_d_cnt > 0 THEN 1 ELSE 0 END)
                AS bidirectional_cp_cnt,
            avg(g.cp_acct_degree::DOUBLE) AS avg_cp_acct_degree,
            max(g.cp_acct_degree) AS max_cp_acct_degree,
            sum(CASE WHEN g.cp_acct_degree > 1 THEN 1 ELSE 0 END) AS shared_cp_cnt,
            avg(CASE WHEN g.cp_acct_degree > 1 THEN 1.0 ELSE 0.0 END) AS shared_cp_share
        FROM cp_per_acct p
        JOIN (
            SELECT account_id, sum(cp_tx_cnt) AS tot_tx FROM cp_per_acct GROUP BY 1
        ) t USING (account_id)
        JOIN cp_global g USING (counterparty_id)
        GROUP BY p.account_id
    ),
    two_hop AS (
        SELECT
            a.account_id,
            count(DISTINCT b.account_id) AS two_hop_peer_acct_cnt
        FROM cp_per_acct a
        JOIN cp_global g ON a.counterparty_id = g.counterparty_id
            AND g.cp_acct_degree > 1
            AND g.cp_acct_degree <= {_MAX_CP_DEGREE_FOR_2HOP}
        JOIN cp_per_acct b ON a.counterparty_id = b.counterparty_id
            AND a.account_id <> b.account_id
        GROUP BY a.account_id
    ),
    ch_dist AS (
        SELECT
            account_id,
            channel,
            count(*) AS ch_cnt
        FROM _nfpc_tx_scope
        GROUP BY account_id, channel
    ),
    ch_stats AS (
        SELECT
            c.account_id,
            max(c.ch_cnt)::DOUBLE / nullif(sum(c.ch_cnt), 0) AS top_channel_share,
            -sum(
                (c.ch_cnt::DOUBLE / t.tot_tx)
                * ln(c.ch_cnt::DOUBLE / t.tot_tx)
            ) AS channel_entropy
        FROM ch_dist c
        JOIN (
            SELECT account_id, sum(ch_cnt) AS tot_tx FROM ch_dist GROUP BY 1
        ) t USING (account_id)
        GROUP BY c.account_id
    ),
    cust_acct_cnt AS (
        SELECT customer_id, count(*) AS customer_acct_cnt
        FROM customer_account_linkage
        GROUP BY customer_id
    )
    SELECT
        a.account_id,
        l.customer_id,
        'INR' AS currency,
        meta.as_of_date,

        -- Transaction presence & frequency
        CASE WHEN b.tx_cnt IS NOT NULL THEN 1 ELSE 0 END AS has_tx,
        coalesce(b.tx_cnt, 0) AS tx_cnt,
        coalesce(b.debit_cnt, 0) AS debit_cnt,
        coalesce(b.credit_cnt, 0) AS credit_cnt,
        coalesce(b.debit_cnt, 0)::DOUBLE / (coalesce(b.credit_cnt, 0) + 1.0)
            AS debit_credit_cnt_ratio,
        coalesce(b.active_days, 0) AS active_days,
        coalesce(b.span_days, 0.0) AS span_days,
        coalesce(b.tx_cnt, 0)::DOUBLE / nullif(b.active_days, 0) AS tx_per_active_day,
        coalesce(b.tx_cnt, 0)::DOUBLE / (coalesce(b.span_days, 0.0) + 1.0) AS tx_per_span_day,
        datediff('day', a.account_opening_date, meta.as_of_date) AS account_age_at_cutoff_days,
        CASE WHEN b.first_tx_ts IS NOT NULL
                  AND CAST(b.first_tx_ts AS DATE) < a.account_opening_date
             THEN 1 ELSE 0 END AS tx_before_open_flag,

        -- Inflow / outflow totals (INR; gross excludes negative reversals, net includes them)
        coalesce(b.gross_credit_inr, 0.0) AS gross_credit_inr,
        coalesce(b.gross_debit_inr, 0.0) AS gross_debit_inr,
        coalesce(b.net_credit_inr, 0.0) AS net_credit_inr,
        coalesce(b.net_debit_inr, 0.0) AS net_debit_inr,
        coalesce(b.net_cashflow_inr, 0.0) AS net_cashflow_inr,
        least(coalesce(b.gross_credit_inr, 0.0), coalesce(b.gross_debit_inr, 0.0))
            / (greatest(coalesce(b.gross_credit_inr, 0.0), coalesce(b.gross_debit_inr, 0.0)) + 1.0)
            AS flow_balance_ratio,
        coalesce(b.gross_credit_inr, 0.0) / (coalesce(b.gross_debit_inr, 0.0) + 1.0)
            AS credit_to_debit_amt_ratio,

        -- Reversal activity (negative amounts preserved explicitly)
        coalesce(b.reversal_cnt, 0) AS reversal_cnt,
        coalesce(b.reversal_credit_cnt, 0) AS reversal_credit_cnt,
        coalesce(b.reversal_debit_cnt, 0) AS reversal_debit_cnt,
        coalesce(b.reversal_cnt, 0)::DOUBLE / nullif(b.tx_cnt, 0) AS reversal_share,
        coalesce(b.reversal_abs_amt_inr, 0.0) AS reversal_abs_amt_inr,

        -- Amount distribution & structuring (positive non-reversal rows, INR)
        b.amt_mean_inr,
        b.amt_std_inr,
        b.amt_std_inr / nullif(b.amt_mean_inr, 0.0) AS amt_cv,
        b.amt_median_inr,
        b.amt_p75_inr - b.amt_p25_inr AS amt_iqr_inr,
        b.amt_p95_inr,
        b.amt_max_inr,
        b.amt_min_inr,
        ln(1.0 + greatest(coalesce(b.amt_median_inr, 0.0), 0.0)) AS amt_log_median,
        coalesce(b.round_1k_share, 0.0) AS round_1k_share,
        coalesce(b.round_5k_share, 0.0) AS round_5k_share,
        coalesce(b.round_10k_share, 0.0) AS round_10k_share,
        coalesce(b.near_50k_structuring_share, 0.0) AS near_50k_structuring_share,

        -- Velocity, burstiness & rapid pass-through
        coalesce(w.max_tx_1d, 0) AS max_tx_1d,
        coalesce(w.max_tx_7d, 0) AS max_tx_7d,
        coalesce(w.max_tx_30d, 0) AS max_tx_30d,
        coalesce(w.max_tx_90d, 0) AS max_tx_90d,
        coalesce(w.max_tx_1d, 0)::DOUBLE / (coalesce(b.tx_cnt, 0)::DOUBLE
            / greatest(coalesce(b.active_days, 1), 1) + 0.1) AS max_1d_to_mean_daily_ratio,
        coalesce(w.max_tx_7d, 0)::DOUBLE / (coalesce(w.max_tx_30d, 0)::DOUBLE / 4.2857 + 0.1)
            AS max_7d_to_30d_ratio,
        coalesce(w.max_credit_1d_inr, 0.0) AS max_credit_1d_inr,
        coalesce(w.max_debit_1d_inr, 0.0) AS max_debit_1d_inr,
        coalesce(tt.same_ts_tie_cnt, 0) AS same_ts_tie_cnt,
        coalesce(w.rapid_pass_through_cnt, 0) AS rapid_pass_through_cnt,
        coalesce(w.rapid_pass_through_cnt, 0)::DOUBLE / nullif(b.debit_cnt, 0)
            AS rapid_pass_through_share,

        -- Dormancy & reactivation
        w.max_gap_days,
        w.mean_gap_days,
        w.p95_gap_days,
        coalesce(w.gaps_gt_30d_cnt, 0) AS gaps_gt_30d_cnt,
        coalesce(w.gaps_gt_90d_cnt, 0) AS gaps_gt_90d_cnt,
        coalesce(w.post_dormancy_30d_max_tx_7d, 0) AS post_dormancy_30d_max_tx_7d,
        coalesce(w.post_dormancy_90d_max_tx_7d, 0) AS post_dormancy_90d_max_tx_7d,

        -- Counterparty diversity, concentration & bipartite connectivity
        coalesce(b.distinct_cp_cnt, 0) AS distinct_cp_cnt,
        coalesce(b.distinct_credit_cp_cnt, 0) AS distinct_credit_cp_cnt,
        coalesce(b.distinct_debit_cp_cnt, 0) AS distinct_debit_cp_cnt,
        CASE WHEN b.tx_cnt IS NOT NULL AND b.tx_cnt > 0
             THEN 1.0 - (b.distinct_cp_cnt::DOUBLE / b.tx_cnt)
             ELSE 0.0 END AS repeat_cp_tx_share,
        coalesce(cc.top1_cp_share, 0.0) AS top1_cp_share,
        coalesce(cc.cp_hhi, 0.0) AS cp_hhi,
        coalesce(cc.bidirectional_cp_cnt, 0) AS bidirectional_cp_cnt,
        coalesce(cc.avg_cp_acct_degree, 0.0) AS avg_cp_acct_degree,
        coalesce(cc.max_cp_acct_degree, 0) AS max_cp_acct_degree,
        coalesce(cc.shared_cp_cnt, 0) AS shared_cp_cnt,
        coalesce(cc.shared_cp_share, 0.0) AS shared_cp_share,
        coalesce(th.two_hop_peer_acct_cnt, 0) AS two_hop_peer_acct_cnt,

        -- Temporal & channel patterns
        coalesce(b.night_tx_share, 0.0) AS night_tx_share,
        coalesce(b.weekend_tx_share, 0.0) AS weekend_tx_share,
        coalesce(b.month_end_boundary_share, 0.0) AS month_end_boundary_share,
        coalesce(b.distinct_channels, 0) AS distinct_channels,
        coalesce(b.distinct_mccs, 0) AS distinct_mccs,
        coalesce(b.upi_tx_share, 0.0) AS upi_tx_share,
        coalesce(cs.top_channel_share, 0.0) AS top_channel_share,
        coalesce(cs.channel_entropy, 0.0) AS channel_entropy,

        -- Safe static account attributes (freeze_date / unfreeze_date / account_status EXCLUDED)
        a.product_code,
        a.product_family,
        a.nomination_flag,
        a.cheque_allowed,
        a.cheque_availed,
        a.num_chequebooks,
        a.kyc_compliant,
        a.rural_branch,
        a.avg_balance,
        a.monthly_avg_balance,
        a.quarterly_avg_balance,
        a.daily_avg_balance,
        CASE WHEN coalesce(a.avg_balance, 0.0) < 0.0 THEN 1 ELSE 0 END AS has_neg_balance,
        CASE WHEN a.branch_pin IS NULL THEN 1 ELSE 0 END AS branch_pin_missing,
        CASE WHEN a.avg_balance IS NULL THEN 1 ELSE 0 END AS avg_bal_missing,
        CASE WHEN a.last_kyc_date < a.account_opening_date THEN 1 ELSE 0 END
            AS kyc_before_open_flag,
        {mobile_select}

        -- Safe customer & product attributes
        datediff('day', c.date_of_birth, meta.as_of_date) / 365.25 AS customer_age_years,
        datediff('day', c.relationship_start_date, meta.as_of_date) / 365.25 AS rel_tenure_years,
        c.pan_available,
        c.aadhaar_available,
        c.passport_available,
        c.mobile_banking_flag,
        c.internet_banking_flag,
        c.atm_card_flag,
        c.demat_flag,
        c.credit_card_flag,
        c.fastag_flag,
        CASE WHEN c.customer_pin IS DISTINCT FROM c.permanent_pin THEN 1 ELSE 0 END
            AS pin_mismatch_flag,
        CASE WHEN a.branch_pin IS NOT NULL AND c.customer_pin IS NOT NULL
                  AND CAST(a.branch_pin AS BIGINT) <> c.customer_pin
             THEN 1 ELSE 0 END AS branch_cust_pin_mismatch,
        coalesce(cac.customer_acct_cnt, 1) AS customer_acct_cnt,
        coalesce(pd.loan_count, 0) AS loan_count,
        coalesce(pd.cc_count, 0) AS cc_count,
        coalesce(pd.od_count, 0) AS od_count,
        coalesce(pd.ka_count, 0) AS ka_count,
        coalesce(pd.sa_count, 0) AS sa_count,
        coalesce(pd.loan_sum, 0.0) AS loan_sum,
        coalesce(pd.cc_sum, 0.0) AS cc_sum,
        coalesce(pd.od_sum, 0.0) AS od_sum,
        coalesce(pd.ka_sum, 0.0) AS ka_sum,
        coalesce(pd.sa_sum, 0.0) AS sa_sum
    FROM accounts_safe a
    CROSS JOIN meta
    LEFT JOIN base_agg b USING (account_id)
    LEFT JOIN ts_ties tt USING (account_id)
    LEFT JOIN win_agg w USING (account_id)
    LEFT JOIN cp_conc cc USING (account_id)
    LEFT JOIN two_hop th USING (account_id)
    LEFT JOIN ch_stats cs USING (account_id)
    LEFT JOIN customer_account_linkage l USING (account_id)
    LEFT JOIN customers_safe c ON l.customer_id = c.customer_id
    LEFT JOIN cust_acct_cnt cac ON l.customer_id = cac.customer_id
    LEFT JOIN product_details pd ON l.customer_id = pd.customer_id
    ORDER BY a.account_id
    """

    if out_parquet is not None:
        out = Path(out_parquet)
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY ({query}) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        df = con.execute(
            f"SELECT * FROM read_parquet({_sql_quote(out)}) ORDER BY account_id"
        ).df()
    else:
        df = con.execute(query).df()

    assert_no_leaky_columns(df.columns)
    return df
