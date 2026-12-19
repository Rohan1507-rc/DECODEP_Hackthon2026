"""Transaction Flow Intelligence engine for NFPC Phase 1 (Phase 5A).

Operates out-of-core in DuckDB over the bipartite ledger (`ACCOUNT <-> COUNTERPARTY`),
preserving original `ACCT_*` / `CP_*` namespaces, currency grouping, and reversal
separation.

Analytical caveats:
- NFPC records single-entry account ledger events, NOT direct `ACCT -> ACCT`
  settlement links. Matched pass-through amounts and holding-time proxies use
  *temporal/amount proximity* (`prior_credit_ts < debit_ts` within a window) and
  must NOT be described as direct transaction-level fund tracing.
- Reversal rows (`is_reversal = TRUE`) are tracked separately so they never
  falsely inflate normal inflow/outflow or pass-through ratios.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000
_US_1H = _US_PER_HOUR
_US_24H = 24 * _US_PER_HOUR
_US_7D = 7 * _US_24H


def _sql_quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _tx_where_sql(cutoff_ts: str | None) -> str:
    if cutoff_ts is None:
        return ""
    ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
    return f"WHERE transaction_timestamp <= TIMESTAMP '{ts_str}'"


def _validate_currency_column(
    con: duckdb.DuckDBPyConnection, tx_source: str, where_sql: str
) -> None:
    bad = int(
        con.execute(
            f"""
            SELECT count(*) FROM {tx_source}
            {where_sql}
            {"AND" if where_sql else "WHERE"} (currency IS NULL OR trim(currency) = '')
            """
        ).fetchall()[0][0]
    )
    if bad > 0:
        raise ValueError(f"Found {bad} transaction row(s) with missing/blank currency.")


def build_flow_features(
    con: duckdb.DuckDBPyConnection,
    tx_source: str = "transactions",
    match_window_hours: int = 24,
    extra_window_hours: int | None = None,
    cutoff_ts: str | None = None,
    accounts_view: str | None = None,
    out_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Compute currency-safe, reversal-separated account flow features in DuckDB.

    Args:
        con: DuckDB connection.
        tx_source: View/table expression containing `transaction_id`, `account_id`,
            `counterparty_id`, `transaction_timestamp`, `txn_type`, `amount`,
            `signed_amount`, `currency`, `is_reversal`, `abs_amount`.
        match_window_hours: Lookback window for strictly prior credit matching
            (`prior_credit_ts < debit_ts`, default `24`).
        extra_window_hours: Optional extra rolling window size in hours.
        cutoff_ts: Optional inclusive upper timestamp bound for causal evaluation.
        accounts_view: Optional safe accounts view (`account_id`) to retain
            zero-transaction accounts via `LEFT JOIN`.
        out_parquet: Optional path to persist output as ZSTD Parquet.

    Returns:
        DataFrame keyed by `(account_id, currency)` (plus zero-tx rows defaulted
        to `'INR'` if `accounts_view` is supplied).
    """
    if match_window_hours < 1:
        raise ValueError("match_window_hours must be >= 1.")
    if extra_window_hours is not None and extra_window_hours < 1:
        raise ValueError("extra_window_hours must be >= 1 when specified.")

    where_sql = _tx_where_sql(cutoff_ts)
    _validate_currency_column(con, tx_source, where_sql)

    match_us = int(match_window_hours) * _US_PER_HOUR
    extra_us = int(extra_window_hours) * _US_PER_HOUR if extra_window_hours else None

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW _flow_tx AS
        SELECT
            transaction_id,
            account_id,
            counterparty_id,
            trim(currency) AS currency,
            transaction_timestamp,
            epoch_us(transaction_timestamp)::BIGINT AS ts_us,
            txn_type,
            amount,
            abs_amount,
            signed_amount,
            is_reversal
        FROM {tx_source}
        {where_sql}
        """
    )

    extra_win_col = (
        f", count(*) OVER (PARTITION BY account_id, currency ORDER BY ts_us "
        f"RANGE BETWEEN {extra_us - 1} PRECEDING AND CURRENT ROW) AS tx_extra_win"
        if extra_us is not None
        else ""
    )
    extra_agg_col = (
        ", coalesce(max(tx_extra_win), 0) AS max_tx_extra_window"
        if extra_us is not None
        else ""
    )
    extra_outer_col = (
        ", coalesce(w.max_tx_extra_window, 0) AS max_tx_extra_window"
        if extra_us is not None
        else ""
    )

    core_sql = f"""
    WITH nonrev_win AS (
        SELECT
            account_id,
            currency,
            transaction_id,
            counterparty_id,
            ts_us,
            txn_type,
            amount,
            count(*) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {_US_1H - 1} PRECEDING AND CURRENT ROW
            ) AS tx_1h,
            count(*) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {_US_24H - 1} PRECEDING AND CURRENT ROW
            ) AS tx_24h,
            count(*) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {_US_7D - 1} PRECEDING AND CURRENT ROW
            ) AS tx_7d
            {extra_win_col},
            -- Strictly prior non-reversal credit lookup (same-timestamp excluded via 1 PRECEDING).
            max(CASE WHEN txn_type = 'C' THEN ts_us END) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {match_us} PRECEDING AND 1 PRECEDING
            ) AS prior_credit_ts_us,
            sum(CASE WHEN txn_type = 'C' THEN amount ELSE 0.0 END) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {match_us} PRECEDING AND 1 PRECEDING
            ) AS prior_credit_win_amt,
            -- Strictly prior 1h credit lookup for ultra-rapid pass-through counts.
            max(CASE WHEN txn_type = 'C' THEN ts_us END) OVER (
                PARTITION BY account_id, currency ORDER BY ts_us
                RANGE BETWEEN {_US_1H} PRECEDING AND 1 PRECEDING
            ) AS prior_credit_1h_ts_us,
            lag(txn_type) OVER (
                PARTITION BY account_id, currency, counterparty_id
                ORDER BY ts_us, transaction_id
            ) AS prev_cp_txn_type
        FROM _flow_tx
        WHERE NOT is_reversal
    ),
    debit_matches AS (
        SELECT
            account_id,
            currency,
            amount,
            tx_1h,
            tx_24h,
            tx_7d
            {", tx_extra_win" if extra_us is not None else ""},
            CASE
                WHEN txn_type = 'D' AND prior_credit_ts_us IS NOT NULL
                THEN (ts_us - prior_credit_ts_us) / {_US_PER_MINUTE}.0
                ELSE NULL
            END AS holding_min,
            CASE
                WHEN txn_type = 'D' AND coalesce(prior_credit_win_amt, 0.0) > 0.0
                THEN least(amount, prior_credit_win_amt)
                ELSE 0.0
            END AS matched_flow_amt,
            CASE
                WHEN txn_type = 'D' AND prior_credit_1h_ts_us IS NOT NULL THEN 1 ELSE 0
            END AS is_pt_1h,
            CASE
                WHEN txn_type = 'D' AND prior_credit_ts_us IS NOT NULL THEN 1 ELSE 0
            END AS is_pt_win,
            CASE
                WHEN prev_cp_txn_type IS NOT NULL AND prev_cp_txn_type <> txn_type THEN 1 ELSE 0
            END AS is_cp_alt
        FROM nonrev_win
    ),
    win_agg AS (
        SELECT
            account_id,
            currency,
            count(*) AS nonrev_tx_cnt,
            sum(CASE WHEN matched_flow_amt > 0 THEN 1 ELSE 0 END) AS pt_qualifying_events,
            sum(is_pt_1h) AS pt_1h_event_cnt,
            sum(is_pt_win) AS pt_window_event_cnt,
            sum(matched_flow_amt) AS matched_flow_proxy_amt,
            quantile_cont(holding_min, 0.50) AS holding_time_median_min,
            quantile_cont(holding_min, 0.25) AS holding_time_p25_min,
            min(holding_min) AS holding_time_min_min,
            coalesce(max(tx_1h), 0) AS max_tx_1h,
            coalesce(max(tx_24h), 0) AS max_tx_24h,
            coalesce(max(tx_7d), 0) AS max_tx_7d,
            coalesce(sum(is_cp_alt), 0) AS repeated_flow_cycle_cnt
            {extra_agg_col}
        FROM debit_matches
        GROUP BY 1, 2
    ),
    base_totals AS (
        SELECT
            account_id,
            currency,
            count(*) AS total_tx_cnt,
            sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_inflow_amt,
            sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_outflow_amt,
            sum(signed_amount) AS net_signed_flow_amt,
            sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS reversal_cnt,
            sum(CASE WHEN is_reversal AND txn_type = 'C' THEN abs_amount ELSE 0.0 END)
                AS reversal_credit_abs_amt,
            sum(CASE WHEN is_reversal AND txn_type = 'D' THEN abs_amount ELSE 0.0 END)
                AS reversal_debit_abs_amt,
            min(ts_us) AS min_ts_us,
            max(ts_us) AS max_ts_us,
            min(transaction_timestamp) AS first_tx_ts,
            max(transaction_timestamp) AS last_tx_ts,
            count(DISTINCT counterparty_id) AS distinct_cp_cnt
        FROM _flow_tx
        GROUP BY 1, 2
    ),
    cp_halves AS (
        SELECT
            f.account_id,
            f.currency,
            f.counterparty_id,
            sum(CASE WHEN f.ts_us <= (b.min_ts_us + (b.max_ts_us - b.min_ts_us) / 2)
                     THEN 1 ELSE 0 END) AS early_cnt,
            sum(CASE WHEN f.ts_us > (b.min_ts_us + (b.max_ts_us - b.min_ts_us) / 2)
                     THEN 1 ELSE 0 END) AS late_cnt,
            count(*) AS cp_tot_cnt
        FROM _flow_tx f
        JOIN base_totals b USING (account_id, currency)
        WHERE NOT f.is_reversal
        GROUP BY 1, 2, 3
    ),
    cp_shift AS (
        SELECT
            c.account_id,
            c.currency,
            t.tot_early,
            t.tot_late,
            sum(power(c.cp_tot_cnt::DOUBLE / nullif(t.tot_all, 0), 2)) AS cp_hhi,
            sum(CASE WHEN t.tot_early > 0
                     THEN power(c.early_cnt::DOUBLE / t.tot_early, 2) ELSE 0.0 END) AS cp_hhi_early,
            sum(CASE WHEN t.tot_late > 0
                     THEN power(c.late_cnt::DOUBLE / t.tot_late, 2) ELSE 0.0 END) AS cp_hhi_late,
            sum(CASE WHEN c.early_cnt = 0 AND c.late_cnt > 0 THEN c.late_cnt ELSE 0 END)::DOUBLE
                / nullif(t.tot_late, 0) AS new_cp_late_tx_share,
            max(c.cp_tot_cnt)::DOUBLE / nullif(t.tot_all, 0) AS top1_cp_flow_share
        FROM cp_halves c
        JOIN (
            SELECT account_id, currency,
                   sum(cp_tot_cnt) AS tot_all,
                   sum(early_cnt) AS tot_early,
                   sum(late_cnt) AS tot_late
            FROM cp_halves GROUP BY 1, 2
        ) t USING (account_id, currency)
        GROUP BY 1, 2, t.tot_all, t.tot_early, t.tot_late
    )
    """

    if accounts_view is not None:
        final_sql = f"""
        {core_sql}
        SELECT
            a.account_id,
            coalesce(b.currency, 'INR') AS currency,
            CASE WHEN b.total_tx_cnt IS NOT NULL THEN 1 ELSE 0 END AS has_tx,
            coalesce(b.total_tx_cnt, 0) AS total_tx_cnt,
            coalesce(w.nonrev_tx_cnt, 0) AS nonrev_tx_cnt,
            coalesce(b.gross_inflow_amt, 0.0) AS gross_inflow_amt,
            coalesce(b.gross_outflow_amt, 0.0) AS gross_outflow_amt,
            coalesce(b.net_signed_flow_amt, 0.0) AS net_signed_flow_amt,
            coalesce(b.gross_inflow_amt, 0.0)
                / (coalesce(b.gross_outflow_amt, 0.0) + 1.0) AS inflow_outflow_ratio,
            coalesce(b.reversal_cnt, 0) AS reversal_cnt,
            coalesce(b.reversal_credit_abs_amt, 0.0) AS reversal_credit_abs_amt,
            coalesce(b.reversal_debit_abs_amt, 0.0) AS reversal_debit_abs_amt,
            coalesce(w.matched_flow_proxy_amt, 0.0) AS matched_flow_proxy_amt,
            least(
                coalesce(w.matched_flow_proxy_amt, 0.0) / nullif(b.gross_inflow_amt, 0.0),
                1.0
            ) AS pass_through_ratio_window,
            coalesce(w.pt_qualifying_events, 0) AS pt_qualifying_events,
            coalesce(w.pt_1h_event_cnt, 0) AS pt_1h_event_cnt,
            coalesce(w.pt_window_event_cnt, 0) AS pt_window_event_cnt,
            w.holding_time_median_min,
            w.holding_time_p25_min,
            w.holding_time_min_min,
            coalesce(w.max_tx_1h, 0) AS max_tx_1h,
            coalesce(w.max_tx_24h, 0) AS max_tx_24h,
            coalesce(w.max_tx_7d, 0) AS max_tx_7d,
            coalesce(w.repeated_flow_cycle_cnt, 0) AS repeated_flow_cycle_cnt,
            coalesce(b.distinct_cp_cnt, 0) AS distinct_cp_cnt,
            coalesce(cs.cp_hhi, 0.0) AS cp_hhi,
            CASE
                WHEN coalesce(cs.tot_early, 0) > 0 AND coalesce(cs.tot_late, 0) > 0
                THEN coalesce(cs.cp_hhi_late, 0.0) - coalesce(cs.cp_hhi_early, 0.0)
                ELSE 0.0
            END AS cp_hhi_shift,
            coalesce(cs.new_cp_late_tx_share, 0.0) AS new_cp_late_tx_share,
            coalesce(cs.top1_cp_flow_share, 0.0) AS top1_cp_flow_share,
            b.first_tx_ts,
            b.last_tx_ts
            {extra_outer_col}
        FROM {accounts_view} a
        LEFT JOIN base_totals b ON a.account_id = b.account_id
        LEFT JOIN win_agg w ON b.account_id = w.account_id AND b.currency = w.currency
        LEFT JOIN cp_shift cs ON b.account_id = cs.account_id AND b.currency = cs.currency
        ORDER BY a.account_id, coalesce(b.currency, 'INR')
        """
    else:
        final_sql = f"""
        {core_sql}
        SELECT
            b.account_id,
            b.currency,
            1 AS has_tx,
            b.total_tx_cnt,
            coalesce(w.nonrev_tx_cnt, 0) AS nonrev_tx_cnt,
            b.gross_inflow_amt,
            b.gross_outflow_amt,
            b.net_signed_flow_amt,
            b.gross_inflow_amt / (b.gross_outflow_amt + 1.0) AS inflow_outflow_ratio,
            b.reversal_cnt,
            b.reversal_credit_abs_amt,
            b.reversal_debit_abs_amt,
            coalesce(w.matched_flow_proxy_amt, 0.0) AS matched_flow_proxy_amt,
            least(
                coalesce(w.matched_flow_proxy_amt, 0.0) / nullif(b.gross_inflow_amt, 0.0),
                1.0
            ) AS pass_through_ratio_window,
            coalesce(w.pt_qualifying_events, 0) AS pt_qualifying_events,
            coalesce(w.pt_1h_event_cnt, 0) AS pt_1h_event_cnt,
            coalesce(w.pt_window_event_cnt, 0) AS pt_window_event_cnt,
            w.holding_time_median_min,
            w.holding_time_p25_min,
            w.holding_time_min_min,
            coalesce(w.max_tx_1h, 0) AS max_tx_1h,
            coalesce(w.max_tx_24h, 0) AS max_tx_24h,
            coalesce(w.max_tx_7d, 0) AS max_tx_7d,
            coalesce(w.repeated_flow_cycle_cnt, 0) AS repeated_flow_cycle_cnt,
            b.distinct_cp_cnt,
            coalesce(cs.cp_hhi, 0.0) AS cp_hhi,
            CASE
                WHEN coalesce(cs.tot_early, 0) > 0 AND coalesce(cs.tot_late, 0) > 0
                THEN coalesce(cs.cp_hhi_late, 0.0) - coalesce(cs.cp_hhi_early, 0.0)
                ELSE 0.0
            END AS cp_hhi_shift,
            coalesce(cs.new_cp_late_tx_share, 0.0) AS new_cp_late_tx_share,
            coalesce(cs.top1_cp_flow_share, 0.0) AS top1_cp_flow_share,
            b.first_tx_ts,
            b.last_tx_ts
            {extra_outer_col}
        FROM base_totals b
        LEFT JOIN win_agg w USING (account_id, currency)
        LEFT JOIN cp_shift cs USING (account_id, currency)
        ORDER BY b.account_id, b.currency
        """

    if out_parquet is not None:
        out = Path(out_parquet)
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY ({final_sql}) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        return con.execute(
            f"SELECT * FROM read_parquet({_sql_quote(out)}) ORDER BY account_id, currency"
        ).df()
    return con.execute(final_sql).df()


def extract_flow_evidence_events(
    con: duckdb.DuckDBPyConnection,
    account_id: str,
    tx_source: str = "transactions",
    match_window_hours: int = 24,
    limit: int = 10,
    cutoff_ts: str | None = None,
) -> list[dict]:
    """Return bounded, traceable pass-through proximity events for one account.

    Each event pairs a non-reversal debit with the most recent strictly earlier
    non-reversal credit in the same currency within `match_window_hours`.
    Never claims direct funds tracing — strictly temporal/amount proximity.
    """
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100.")
    if match_window_hours < 1:
        raise ValueError("match_window_hours must be >= 1.")

    if cutoff_ts is not None:
        ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
        where_ts = f"AND transaction_timestamp <= TIMESTAMP '{ts_str}'"
    else:
        where_ts = ""
    match_us = int(match_window_hours) * _US_PER_HOUR

    rows = con.execute(
        f"""
        WITH acct_tx AS (
            SELECT
                transaction_id, account_id, counterparty_id, trim(currency) AS currency,
                transaction_timestamp, epoch_us(transaction_timestamp)::BIGINT AS ts_us,
                txn_type, amount
            FROM {tx_source}
            WHERE account_id = ? AND NOT is_reversal {where_ts}
        ),
        pairs AS (
            SELECT
                d.account_id,
                d.currency,
                d.transaction_id AS debit_tx_id,
                d.transaction_timestamp AS debit_ts,
                d.amount AS debit_amount,
                d.counterparty_id AS debit_counterparty_id,
                c.transaction_id AS credit_tx_id,
                c.transaction_timestamp AS credit_ts,
                c.amount AS credit_amount,
                c.counterparty_id AS credit_counterparty_id,
                (d.ts_us - c.ts_us) / {_US_PER_MINUTE}.0 AS holding_time_min,
                least(d.amount, c.amount) AS matched_proxy_amt,
                row_number() OVER (
                    PARTITION BY d.transaction_id ORDER BY c.ts_us DESC, c.transaction_id DESC
                ) AS rn
            FROM acct_tx d
            JOIN acct_tx c
                ON d.currency = c.currency
                AND c.txn_type = 'C'
                AND c.ts_us < d.ts_us
                AND (d.ts_us - c.ts_us) <= {match_us}
            WHERE d.txn_type = 'D'
        )
        SELECT
            account_id, currency, debit_tx_id, debit_ts, debit_amount, debit_counterparty_id,
            credit_tx_id, credit_ts, credit_amount, credit_counterparty_id,
            holding_time_min, matched_proxy_amt
        FROM pairs
        WHERE rn = 1
        ORDER BY matched_proxy_amt DESC, holding_time_min ASC, debit_tx_id ASC
        LIMIT ?
        """,
        [account_id, int(limit)],
    ).fetchall()

    return [
        {
            "account_id": str(r[0]),
            "currency": str(r[1]),
            "debit_tx_id": str(r[2]),
            "debit_ts": str(r[3]),
            "debit_amount": float(r[4]),
            "debit_counterparty_id": str(r[5]),
            "credit_tx_id": str(r[6]),
            "credit_ts": str(r[7]),
            "credit_amount": float(r[8]),
            "credit_counterparty_id": str(r[9]),
            "holding_time_min": round(float(r[10]), 2),
            "matched_proxy_amt": float(r[11]),
            "method": f"nearest_prior_credit_proximity_{match_window_hours}h",
            "disclaimer": (
                "Temporal/amount proximity pairing only; does not prove direct "
                "transaction-level tracing of identical funds."
            ),
        }
        for r in rows
    ]
