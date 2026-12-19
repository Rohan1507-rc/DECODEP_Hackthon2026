"""Tests for out-of-core DuckDB NFPC account-level feature engineering."""

from __future__ import annotations

from pathlib import Path

import pytest

from aml.nfpc_data import ALL_LEAKY_COLS, open_duckdb, register_nfpc_views
from aml.nfpc_features import build_nfpc_account_features
from tests.test_nfpc_data import _write_nfpc_fixture


def test_account_features_exact_values_and_zero_tx_support(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    con = open_duckdb(memory_limit="256MB", threads=2, temp_directory=tmp_path / "tmp")
    try:
        register_nfpc_views(con, raw)
        df = build_nfpc_account_features(con)
    finally:
        con.close()

    # All 4 accounts preserved including zero-transaction ACCT_003.
    assert list(df["account_id"]) == ["ACCT_001", "ACCT_002", "ACCT_003", "ACCT_004"]

    # Zero leakage & target strictly absent.
    assert "is_mule" not in df.columns
    assert not (set(df.columns) & set(ALL_LEAKY_COLS))
    assert "has_mobile_update" not in df.columns

    by_id = df.set_index("account_id")

    # ACCT_001: 4 txns (TXN_1: +10k C, TXN_2: -1k C rev, TXN_3: +9k D, TXN_4: +45k D)
    a1 = by_id.loc["ACCT_001"]
    assert a1["currency"] == "INR"
    assert int(a1["has_tx"]) == 1
    assert int(a1["tx_cnt"]) == 4
    assert int(a1["credit_cnt"]) == 2
    assert int(a1["debit_cnt"]) == 2
    assert int(a1["reversal_cnt"]) == 1
    assert int(a1["reversal_credit_cnt"]) == 1
    assert int(a1["reversal_debit_cnt"]) == 0
    assert float(a1["gross_credit_inr"]) == pytest.approx(10000.0)
    assert float(a1["net_credit_inr"]) == pytest.approx(9000.0)
    assert float(a1["gross_debit_inr"]) == pytest.approx(54000.0)
    assert float(a1["net_cashflow_inr"]) == pytest.approx(-45000.0)
    assert float(a1["reversal_abs_amt_inr"]) == pytest.approx(1000.0)
    assert float(a1["reversal_share"]) == pytest.approx(0.25)
    assert float(a1["near_50k_structuring_share"]) == pytest.approx(1.0 / 3.0)
    # Dormancy gap: 2024-01-10 10:00 -> 2024-05-01 12:00 (> 90 days)
    assert int(a1["gaps_gt_90d_cnt"]) == 1
    assert int(a1["post_dormancy_90d_max_tx_7d"]) == 1
    # Rapid pass-through: TXN_3 (9000 D at 10:00) after TXN_1 (10000 C at 02:00) -> 0.9x.
    assert int(a1["rapid_pass_through_cnt"]) == 1
    # Bipartite connectivity: CP_SHARED shared with ACCT_002; CP_OUT unique.
    assert int(a1["distinct_cp_cnt"]) == 2
    assert int(a1["bidirectional_cp_cnt"]) == 1
    assert int(a1["shared_cp_cnt"]) == 1
    assert float(a1["shared_cp_share"]) == pytest.approx(0.5)
    assert int(a1["two_hop_peer_acct_cnt"]) == 1
    # Data anomaly & multi-account flags.
    assert int(a1["kyc_before_open_flag"]) == 1
    assert int(a1["pin_mismatch_flag"]) == 1
    assert int(a1["customer_acct_cnt"]) == 2

    # ACCT_002: same-timestamp tie (TXN_5 & TXN_6 both 2024-05-02 12:00:00) + missing balance/pin.
    a2 = by_id.loc["ACCT_002"]
    assert int(a2["same_ts_tie_cnt"]) == 2
    assert int(a2["branch_pin_missing"]) == 1
    assert int(a2["avg_bal_missing"]) == 1
    assert int(a2["reversal_debit_cnt"]) == 1
    assert float(a2["net_cashflow_inr"]) == pytest.approx(5500.0)

    # ACCT_003: zero-transaction account retained cleanly.
    a3 = by_id.loc["ACCT_003"]
    assert int(a3["has_tx"]) == 0
    assert int(a3["tx_cnt"]) == 0
    assert float(a3["gross_credit_inr"]) == 0.0
    assert float(a3["gross_debit_inr"]) == 0.0
    assert int(a3["has_neg_balance"]) == 1
    assert int(a3["two_hop_peer_acct_cnt"]) == 0

    # ACCT_004: isolated counterparty.
    a4 = by_id.loc["ACCT_004"]
    assert int(a4["shared_cp_cnt"]) == 0
    assert int(a4["two_hop_peer_acct_cnt"]) == 0
    assert int(a4["customer_acct_cnt"]) == 1


def test_cutoff_ts_prevents_future_leakage_and_parquet_write(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    out_pq = tmp_path / "features" / "accounts_cutoff.parquet"
    con = open_duckdb(memory_limit="256MB", threads=2)
    try:
        register_nfpc_views(con, raw)
        df = build_nfpc_account_features(
            con, cutoff_ts="2024-02-01 00:00:00", out_parquet=out_pq
        )
    finally:
        con.close()

    assert out_pq.is_file()
    by_id = df.set_index("account_id")
    # After 2024-02-01 cutoff, May 2024 transactions must be excluded completely.
    assert int(by_id.loc["ACCT_001", "tx_cnt"]) == 3
    assert int(by_id.loc["ACCT_001", "gaps_gt_90d_cnt"]) == 0
    assert int(by_id.loc["ACCT_002", "has_tx"]) == 0
    assert int(by_id.loc["ACCT_004", "has_tx"]) == 0
