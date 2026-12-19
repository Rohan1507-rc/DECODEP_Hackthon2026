"""Tests for the DuckDB-backed NFPC Phase 1 data adapter."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aml.nfpc_data import (
    ALL_LEAKY_COLS,
    assert_no_leaky_columns,
    build_transaction_parquet,
    customer_grouped_folds,
    extract_bipartite_subgraph,
    load_nfpc_split_frames,
    open_duckdb,
    register_nfpc_views,
    validate_nfpc_integrity,
)


def _write_nfpc_fixture(root: Path) -> Path:
    """Create a deterministic mini NFPC dataset with two transaction shards."""
    root.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([
        {
            "account_id": "ACCT_001", "account_status": "frozen", "product_code": 100,
            "currency_code": 1, "account_opening_date": "2022-01-10", "branch_code": 10,
            "branch_pin": 110001, "avg_balance": 5000.0, "product_family": "S",
            "nomination_flag": "Y", "cheque_allowed": "Y", "cheque_availed": "N",
            "num_chequebooks": 0, "last_mobile_update_date": "2025-02-01",
            "kyc_compliant": "Y", "last_kyc_date": "2021-01-01", "rural_branch": "N",
            "monthly_avg_balance": 5000.0, "quarterly_avg_balance": 4800.0,
            "daily_avg_balance": 5100.0, "freeze_date": "2024-06-01",
            "unfreeze_date": "",
        },
        {
            "account_id": "ACCT_002", "account_status": "active", "product_code": 100,
            "currency_code": 1, "account_opening_date": "2021-05-01", "branch_code": 10,
            "branch_pin": "", "avg_balance": "", "product_family": "S",
            "nomination_flag": "N", "cheque_allowed": "Y", "cheque_availed": "Y",
            "num_chequebooks": 1, "last_mobile_update_date": "",
            "kyc_compliant": "N", "last_kyc_date": "2022-05-01", "rural_branch": "Y",
            "monthly_avg_balance": "", "quarterly_avg_balance": 0.0,
            "daily_avg_balance": 0.0, "freeze_date": "",
            "unfreeze_date": "",
        },
        {
            "account_id": "ACCT_003", "account_status": "active", "product_code": 200,
            "currency_code": 1, "account_opening_date": "2020-01-01", "branch_code": 20,
            "branch_pin": 400001, "avg_balance": -250.0, "product_family": "O",
            "nomination_flag": "N", "cheque_allowed": "N", "cheque_availed": "N",
            "num_chequebooks": 0, "last_mobile_update_date": "",
            "kyc_compliant": "Y", "last_kyc_date": "2023-01-01", "rural_branch": "N",
            "monthly_avg_balance": -200.0, "quarterly_avg_balance": -100.0,
            "daily_avg_balance": -300.0, "freeze_date": "",
            "unfreeze_date": "",
        },
        {
            "account_id": "ACCT_004", "account_status": "active", "product_code": 100,
            "currency_code": 1, "account_opening_date": "2023-03-01", "branch_code": 20,
            "branch_pin": 400001, "avg_balance": 1000.0, "product_family": "K",
            "nomination_flag": "Y", "cheque_allowed": "Y", "cheque_availed": "N",
            "num_chequebooks": 0, "last_mobile_update_date": "",
            "kyc_compliant": "Y", "last_kyc_date": "2023-06-01", "rural_branch": "N",
            "monthly_avg_balance": 1000.0, "quarterly_avg_balance": 1000.0,
            "daily_avg_balance": 1000.0, "freeze_date": "",
            "unfreeze_date": "",
        },
    ]).to_csv(root / "accounts.csv", index=False)

    # CUST_001 holds both ACCT_001 and ACCT_002 (multi-account customer).
    pd.DataFrame([
        {
            "customer_id": "CUST_001", "date_of_birth": "1990-01-01",
            "relationship_start_date": "2018-01-01", "pan_available": "Y",
            "aadhaar_available": "Y", "passport_available": "N",
            "mobile_banking_flag": "Y", "internet_banking_flag": "Y",
            "atm_card_flag": "Y", "demat_flag": "N", "credit_card_flag": "N",
            "fastag_flag": "N", "customer_pin": 110001, "permanent_pin": 110099,
        },
        {
            "customer_id": "CUST_002", "date_of_birth": "1985-06-15",
            "relationship_start_date": "2015-01-01", "pan_available": "",
            "aadhaar_available": "", "passport_available": "N",
            "mobile_banking_flag": "N", "internet_banking_flag": "N",
            "atm_card_flag": "Y", "demat_flag": "N", "credit_card_flag": "N",
            "fastag_flag": "N", "customer_pin": 400001, "permanent_pin": 400001,
        },
        {
            "customer_id": "CUST_003", "date_of_birth": "1995-03-20",
            "relationship_start_date": "2020-01-01", "pan_available": "Y",
            "aadhaar_available": "Y", "passport_available": "Y",
            "mobile_banking_flag": "Y", "internet_banking_flag": "N",
            "atm_card_flag": "Y", "demat_flag": "Y", "credit_card_flag": "Y",
            "fastag_flag": "N", "customer_pin": 400001, "permanent_pin": 400001,
        },
    ]).to_csv(root / "customers.csv", index=False)

    pd.DataFrame([
        {"customer_id": "CUST_001", "account_id": "ACCT_001"},
        {"customer_id": "CUST_001", "account_id": "ACCT_002"},
        {"customer_id": "CUST_002", "account_id": "ACCT_003"},
        {"customer_id": "CUST_003", "account_id": "ACCT_004"},
    ]).to_csv(root / "customer_account_linkage.csv", index=False)

    pd.DataFrame([
        {
            "customer_id": "CUST_001", "loan_sum": "", "loan_count": 0,
            "cc_sum": "", "cc_count": 0, "od_sum": 0.0, "od_count": 0,
            "ka_sum": 0.0, "ka_count": 0, "sa_sum": 5000.0, "sa_count": 2,
        },
        {
            "customer_id": "CUST_002", "loan_sum": -10000.0, "loan_count": 1,
            "cc_sum": -500.0, "cc_count": 1, "od_sum": -250.0, "od_count": 1,
            "ka_sum": 0.0, "ka_count": 0, "sa_sum": 0.0, "sa_count": 0,
        },
        {
            "customer_id": "CUST_003", "loan_sum": "", "loan_count": 0,
            "cc_sum": "", "cc_count": 0, "od_sum": 0.0, "od_count": 0,
            "ka_sum": 1000.0, "ka_count": 1, "sa_sum": 0.0, "sa_count": 0,
        },
    ]).to_csv(root / "product_details.csv", index=False)

    # Sparse date column `mule_flag_date` (all blank except last row tests typing).
    pd.DataFrame([
        {
            "account_id": "ACCT_002", "is_mule": 0, "mule_flag_date": "",
            "alert_reason": "", "flagged_by_branch": "",
        },
        {
            "account_id": "ACCT_003", "is_mule": 0, "mule_flag_date": "",
            "alert_reason": "", "flagged_by_branch": "",
        },
        {
            "account_id": "ACCT_001", "is_mule": 1, "mule_flag_date": "2024-06-05",
            "alert_reason": "Rapid Movement of Funds", "flagged_by_branch": 10,
        },
    ]).to_csv(root / "train_labels.csv", index=False)

    pd.DataFrame([{"account_id": "ACCT_004"}]).to_csv(root / "test_accounts.csv", index=False)

    # Shard 0: ACCT_001 receives 10000 C, reverses -1000 C, sends 9000 D within 24h.
    pd.DataFrame([
        {
            "transaction_id": "TXN_1", "account_id": "ACCT_001",
            "transaction_timestamp": "2024-01-10 02:00:00", "mcc_code": 5651,
            "channel": "UPC", "amount": 10000.0, "txn_type": "C",
            "counterparty_id": "CP_SHARED",
        },
        {
            "transaction_id": "TXN_2", "account_id": "ACCT_001",
            "transaction_timestamp": "2024-01-10 04:00:00", "mcc_code": 5651,
            "channel": "UPC", "amount": -1000.0, "txn_type": "C",
            "counterparty_id": "CP_SHARED",
        },
        {
            "transaction_id": "TXN_3", "account_id": "ACCT_001",
            "transaction_timestamp": "2024-01-10 10:00:00", "mcc_code": 6011,
            "channel": "UPD", "amount": 9000.0, "txn_type": "D",
            "counterparty_id": "CP_OUT",
        },
    ]).to_csv(root / "transactions_part_0.csv", index=False)

    # Shard 1: ACCT_001 reactivates after >90d gap; ACCT_002 shares CP_SHARED.
    # ACCT_003 has zero transactions; ACCT_004 is isolated on CP_ONLY4.
    pd.DataFrame([
        {
            "transaction_id": "TXN_4", "account_id": "ACCT_001",
            "transaction_timestamp": "2024-05-01 12:00:00", "mcc_code": 6011,
            "channel": "IPM", "amount": 45000.0, "txn_type": "D",
            "counterparty_id": "CP_SHARED",
        },
        {
            "transaction_id": "TXN_5", "account_id": "ACCT_002",
            "transaction_timestamp": "2024-05-02 12:00:00", "mcc_code": 5651,
            "channel": "UPC", "amount": 5000.0, "txn_type": "C",
            "counterparty_id": "CP_SHARED",
        },
        {
            "transaction_id": "TXN_6", "account_id": "ACCT_002",
            "transaction_timestamp": "2024-05-02 12:00:00", "mcc_code": 5651,
            "channel": "UPD", "amount": -500.0, "txn_type": "D",
            "counterparty_id": "CP_SHARED",
        },
        {
            "transaction_id": "TXN_7", "account_id": "ACCT_004",
            "transaction_timestamp": "2024-05-03 15:00:00", "mcc_code": 5411,
            "channel": "END", "amount": 1200.0, "txn_type": "C",
            "counterparty_id": "CP_ONLY4",
        },
    ]).to_csv(root / "transactions_part_1.csv", index=False)

    return root


def test_schema_reversals_and_leakage_quarantine(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    con = open_duckdb(memory_limit="256MB", threads=2, temp_directory=tmp_path / "tmp")
    try:
        register_nfpc_views(con, raw)
        stats = validate_nfpc_integrity(con)
        assert stats["tx_rows"] == 7
        assert stats["tx_reversal_rows"] == 2
        assert stats["tx_duplicate_ids"] == 0
        assert stats["tx_invalid_txn_type"] == 0
        assert stats["cp_account_overlap"] == 0
        assert stats["train_test_overlap"] == 0

        # Verify explicit DATE typing on sparse mule_flag_date.
        dtype = con.execute(
            "SELECT typeof(mule_flag_date) FROM train_label_metadata WHERE is_mule = 1"
        ).fetchone()[0]
        assert dtype == "DATE"

        # Verify leaky columns are absent from accounts_safe and train_targets.
        safe_cols = set(con.execute("SELECT * FROM accounts_safe LIMIT 0").df().columns)
        target_cols = set(con.execute("SELECT * FROM train_targets LIMIT 0").df().columns)
        assert not (safe_cols & set(ALL_LEAKY_COLS))
        assert target_cols == {"account_id", "is_mule"}

        # Signed accounting: credit reversal is negative, debit reversal is positive.
        signed = dict(
            con.execute("SELECT transaction_id, signed_amount FROM transactions").fetchall()
        )
        assert signed["TXN_1"] == 10000.0
        assert signed["TXN_2"] == -1000.0
        assert signed["TXN_3"] == -9000.0
        assert signed["TXN_6"] == 500.0
    finally:
        con.close()


def test_parquet_roundtrip_and_invalid_txn_type_rejected(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    pq = build_transaction_parquet(
        raw, tmp_path / "cache" / "tx.parquet", memory_limit="256MB", threads=2
    )
    assert pq.is_file()

    con = open_duckdb(memory_limit="256MB", threads=2)
    try:
        register_nfpc_views(con, raw, tx_parquet=pq)
        rows = con.execute("SELECT count(*), sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) "
                           "FROM transactions").fetchone()
        assert rows == (7, 2)
    finally:
        con.close()

    # Corrupt txn_type must fail loudly during Parquet conversion.
    bad_raw = _write_nfpc_fixture(tmp_path / "bad_raw")
    bad_tx = pd.read_csv(bad_raw / "transactions_part_0.csv")
    bad_tx.loc[0, "txn_type"] = "X"
    bad_tx.to_csv(bad_raw / "transactions_part_0.csv", index=False)
    with pytest.raises(ValueError, match="invalid txn_type"):
        build_transaction_parquet(
            bad_raw, tmp_path / "bad_cache" / "tx.parquet", memory_limit="256MB", threads=2
        )


def test_duplicate_detection(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    df = pd.read_csv(raw / "transactions_part_0.csv")
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(
        raw / "transactions_part_0.csv", index=False
    )
    con = open_duckdb(memory_limit="256MB", threads=2)
    try:
        register_nfpc_views(con, raw)
        stats = validate_nfpc_integrity(con)
        assert stats["tx_rows"] == 8
        assert stats["tx_duplicate_ids"] == 1
    finally:
        con.close()


def test_bipartite_subgraph_respects_namespaces_and_bounds(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    con = open_duckdb(memory_limit="256MB", threads=2)
    try:
        register_nfpc_views(con, raw)
        sub1 = extract_bipartite_subgraph(con, ["ACCT_001"], hops=1, max_nodes=20, max_edges=20)
        assert set(sub1["nodes"]["node_type"]) == {"account", "counterparty"}
        assert set(sub1["nodes"].loc[sub1["nodes"]["node_type"] == "account", "node_id"]) == {
            "ACCT_001"
        }
        assert set(sub1["edges"]["counterparty_id"]) == {"CP_SHARED", "CP_OUT"}

        # Hop 2 discovers ACCT_002 via CP_SHARED, NOT isolated ACCT_004.
        sub2 = extract_bipartite_subgraph(con, ["ACCT_001"], hops=2, max_nodes=20, max_edges=20)
        accts = set(sub2["nodes"].loc[sub2["nodes"]["node_type"] == "account", "node_id"])
        assert accts == {"ACCT_001", "ACCT_002"}
        assert "ACCT_004" not in accts

        # Strict node/edge cap enforcement.
        capped = extract_bipartite_subgraph(con, ["ACCT_001"], hops=2, max_nodes=2, max_edges=2)
        assert len(capped["nodes"]) <= 2
        assert len(capped["edges"]) <= 2

        # Reversal counts preserved on edge summary.
        shared_edge = sub2["edges"].loc[
            (sub2["edges"]["account_id"] == "ACCT_001")
            & (sub2["edges"]["counterparty_id"] == "CP_SHARED")
        ].iloc[0]
        assert int(shared_edge["reversal_count"]) == 1
        assert float(shared_edge["gross_credit_inr"]) == 10000.0
    finally:
        con.close()


def test_label_separation_and_customer_grouped_folds(tmp_path: Path) -> None:
    raw = _write_nfpc_fixture(tmp_path / "raw")
    con = open_duckdb(memory_limit="256MB", threads=2)
    try:
        register_nfpc_views(con, raw)
        train_targets, test_accounts, linkage = load_nfpc_split_frames(con)
        assert set(train_targets["account_id"]) == {"ACCT_001", "ACCT_002", "ACCT_003"}
        assert set(test_accounts["account_id"]) == {"ACCT_004"}

        folds = customer_grouped_folds(train_targets, linkage, n_splits=2, seed=7)
        for tr_idx, va_idx in folds:
            tr_accts = set(train_targets.iloc[tr_idx]["account_id"])
            va_accts = set(train_targets.iloc[va_idx]["account_id"])
            assert not (tr_accts & va_accts)
            # ACCT_001 and ACCT_002 share CUST_001, so they must stay in the same fold.
            assert ({"ACCT_001", "ACCT_002"} <= tr_accts) or (
                {"ACCT_001", "ACCT_002"} <= va_accts
            )
    finally:
        con.close()


def test_assert_no_leaky_columns_raises() -> None:
    assert_no_leaky_columns(["tx_cnt", "gross_credit_inr"])
    for col in ALL_LEAKY_COLS:
        with pytest.raises(ValueError, match="Leaky columns"):
            assert_no_leaky_columns(["tx_cnt", col])
