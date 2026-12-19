"""Deterministic tests for Phase 5.1 Coordinated Network Discovery."""

from __future__ import annotations

import pandas as pd
import pytest

from aml.nfpc_data import open_duckdb
from aml.nfpc_network import (
    build_shared_cp_backbone,
    compute_network_stats,
    detect_louvain_communities,
    find_bounded_bipartite_paths,
    find_connected_components,
)


def _register_tx(con, rows: list[dict], accounts: list[dict] | None = None) -> None:
    if rows:
        df = pd.DataFrame(rows)
        df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"])
        df["is_reversal"] = df["is_reversal"].astype(bool)
    else:
        df = pd.DataFrame({
            "transaction_id": pd.Series(dtype="str"),
            "account_id": pd.Series(dtype="str"),
            "counterparty_id": pd.Series(dtype="str"),
            "transaction_timestamp": pd.Series(dtype="datetime64[ns]"),
            "is_reversal": pd.Series(dtype="bool"),
        })
    con.register("_tx_raw", df)
    con.execute("CREATE OR REPLACE VIEW transactions AS SELECT * FROM _tx_raw")
    if accounts is not None:
        adf = pd.DataFrame(accounts)
        con.register("_accts_raw", adf)
        con.execute("CREATE OR REPLACE VIEW accounts_safe AS SELECT * FROM _accts_raw")


def test_empty_graph_and_isolated_accounts() -> None:
    con = open_duckdb(memory_limit="128MB", threads=1)
    try:
        _register_tx(con, [])
        edges, cp_map = build_shared_cp_backbone(con, min_shared_cp=2)
        assert edges.empty
        assert cp_map.empty

        comps, mems = find_connected_components(edges, cp_map, all_accounts=["ACCT_1", "ACCT_2"])
        assert len(comps) == 2
        assert comps["is_isolated"].all()
        assert set(mems["account_id"]) == {"ACCT_1", "ACCT_2"}

        comm = detect_louvain_communities(edges, seeds=(7, 42))
        assert comm["memberships"].empty
        assert comm["size_summary"]["count"] == 0

        stats = compute_network_stats(edges, comps, cp_map, comm)
        assert stats["measured"]["edge_count"] == 0
        assert stats["measured"]["component_count_multi"] == 0
    finally:
        con.close()


def test_shared_cp_thresholds_duplicates_reversals_and_same_branch() -> None:
    rows = [
        # ACCT_1 and ACCT_2 share CP_1 and CP_2 (repeated txns must NOT double count).
        {"transaction_id": "T1", "account_id": "ACCT_1", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
        {"transaction_id": "T1_DUP", "account_id": "ACCT_1", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-01 10:05:00", "is_reversal": False},
        {"transaction_id": "T2", "account_id": "ACCT_1", "counterparty_id": "CP_2",
         "transaction_timestamp": "2024-01-02 10:00:00", "is_reversal": False},
        {"transaction_id": "T3", "account_id": "ACCT_2", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-03 10:00:00", "is_reversal": False},
        # Reversal link on CP_2 tests reversal toggle.
        {"transaction_id": "T4", "account_id": "ACCT_2", "counterparty_id": "CP_2",
         "transaction_timestamp": "2024-01-04 10:00:00", "is_reversal": True},
        # ACCT_3 shares only CP_1 (excluded at threshold=2, included at threshold=1).
        {"transaction_id": "T5", "account_id": "ACCT_3", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-05 10:00:00", "is_reversal": False},
        # Isolated ACCT_4.
        {"transaction_id": "T6", "account_id": "ACCT_4", "counterparty_id": "CP_9",
         "transaction_timestamp": "2024-01-06 10:00:00", "is_reversal": False},
    ]
    accts = [
        {"account_id": "ACCT_1", "branch_code": 100},
        {"account_id": "ACCT_2", "branch_code": 100},
        {"account_id": "ACCT_3", "branch_code": 200},
        {"account_id": "ACCT_4", "branch_code": 300},
    ]
    con = open_duckdb(memory_limit="128MB", threads=1)
    try:
        _register_tx(con, rows, accts)
        e1, _ = build_shared_cp_backbone(con, min_shared_cp=1)
        assert len(e1) == 3  # (1,2), (1,3), (2,3)

        e2, cp2 = build_shared_cp_backbone(con, min_shared_cp=2, accounts_view="accounts_safe")
        assert len(e2) == 1
        assert (e2.iloc[0]["account_a"], e2.iloc[0]["account_b"]) == ("ACCT_1", "ACCT_2")
        assert int(e2.iloc[0]["shared_cp_cnt"]) == 2
        assert bool(e2.iloc[0]["same_branch"]) is True
        assert set(cp2["counterparty_id"]) == {"CP_1", "CP_2"}

        # Excluding reversals drops CP_2 for ACCT_2 -> pair falls below threshold=2.
        e2_norev, _ = build_shared_cp_backbone(
            con, min_shared_cp=2, exclude_reversals=True
        )
        assert e2_norev.empty

        # Temporal cutoff excludes Jan 4 reversal -> ACCT_1/ACCT_2 drop below threshold=2.
        e2_cut, _ = build_shared_cp_backbone(
            con, min_shared_cp=2, cutoff_ts="2024-01-03 23:59:59"
        )
        assert e2_cut.empty

        # Threshold=3 removes all pairs.
        e3, _ = build_shared_cp_backbone(con, min_shared_cp=3)
        assert e3.empty
    finally:
        con.close()


def test_namespace_collision_rejected_and_label_independence() -> None:
    rows = [
        {"transaction_id": "T1", "account_id": "ACCT_1", "counterparty_id": "ACCT_1",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
    ]
    con = open_duckdb(memory_limit="128MB", threads=1)
    try:
        _register_tx(con, rows)
        with pytest.raises(ValueError, match="Namespace collision"):
            build_shared_cp_backbone(con, min_shared_cp=1)
    finally:
        con.close()

    # Flipped labels (never even passed to network builder) cannot alter edges.
    clean_rows = [
        {"transaction_id": "T1", "account_id": "ACCT_1", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
        {"transaction_id": "T2", "account_id": "ACCT_1", "counterparty_id": "CP_2",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
        {"transaction_id": "T3", "account_id": "ACCT_2", "counterparty_id": "CP_1",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
        {"transaction_id": "T4", "account_id": "ACCT_2", "counterparty_id": "CP_2",
         "transaction_timestamp": "2024-01-01 10:00:00", "is_reversal": False},
    ]
    con = open_duckdb(memory_limit="128MB", threads=1)
    try:
        _register_tx(con, [{**r, "is_mule": 0} for r in clean_rows])
        ea, _ = build_shared_cp_backbone(con, min_shared_cp=2)
        _register_tx(con, [{**r, "is_mule": 1} for r in clean_rows])
        eb, _ = build_shared_cp_backbone(con, min_shared_cp=2)
        pd.testing.assert_frame_equal(ea, eb)
    finally:
        con.close()


def test_components_and_louvain_reproducibility_disconnected() -> None:
    # Two disconnected cliques: {A1,A2,A3} and {B1,B2,B3}.
    edges = pd.DataFrame([
        ("ACCT_A1", "ACCT_A2", 3, 0.75, 4.0),
        ("ACCT_A1", "ACCT_A3", 3, 0.75, 4.0),
        ("ACCT_A2", "ACCT_A3", 3, 0.75, 4.0),
        ("ACCT_B1", "ACCT_B2", 2, 0.50, 2.5),
        ("ACCT_B1", "ACCT_B3", 2, 0.50, 2.5),
        ("ACCT_B2", "ACCT_B3", 2, 0.50, 2.5),
    ], columns=["account_a", "account_b", "shared_cp_cnt", "jaccard", "adamic_adar"])

    comps, mems = find_connected_components(edges, all_accounts=["ACCT_ISO"])
    multi = comps[~comps["is_isolated"]]
    assert len(multi) == 2
    assert list(multi["account_count"]) == [3, 3]
    assert list(multi["component_id"]) == ["COMP_00001", "COMP_00002"]
    assert "ACCT_ISO" in set(mems["account_id"])

    r1 = detect_louvain_communities(edges, seeds=(7, 42, 99))
    r2 = detect_louvain_communities(edges, seeds=(7, 42, 99))
    pd.testing.assert_frame_equal(r1["memberships"], r2["memberships"])
    assert r1["pairwise_ari_mean"] == pytest.approx(1.0)
    assert r1["size_summary"]["count"] == 2
    assert r1["size_summary"]["max"] == 3


def test_bounded_bipartite_path_finder_and_guards() -> None:
    # Chain: ACCT_1 - CP_1 - ACCT_2 - CP_2 - ACCT_3 - CP_3 - ACCT_4 (+ cycle back to ACCT_1).
    rows = [
        ("T1", "ACCT_1", "CP_1"), ("T2", "ACCT_2", "CP_1"),
        ("T3", "ACCT_2", "CP_2"), ("T4", "ACCT_3", "CP_2"),
        ("T5", "ACCT_3", "CP_3"), ("T6", "ACCT_4", "CP_3"),
        ("T7", "ACCT_1", "CP_CYC"), ("T8", "ACCT_2", "CP_CYC"),
    ]
    tx = [
        {
            "transaction_id": tid,
            "account_id": aid,
            "counterparty_id": cid,
            "transaction_timestamp": "2024-01-01 00:00:00",
            "is_reversal": False,
        }
        for tid, aid, cid in rows
    ]
    con = open_duckdb(memory_limit="128MB", threads=1)
    try:
        _register_tx(con, tx)
        # 4 hops reaches ACCT_3 from ACCT_1 (ACCT_1 -> CP_1 -> ACCT_2 -> CP_2 -> ACCT_3).
        p4 = find_bounded_bipartite_paths(con, "ACCT_1", "ACCT_3", max_hops=4)
        assert p4["shortest_hops"] == 4
        assert len(p4["paths"]) >= 1
        assert all(p[0]["node_type"] == "account" and p[-1]["node_type"] == "account"
                   for p in p4["paths"])
        # Strictly alternates account <-> counterparty (no self-cycles).
        for p in p4["paths"]:
            ids = [n["id"] for n in p]
            assert len(ids) == len(set(ids))
            for i in range(len(p) - 1):
                assert p[i]["node_type"] != p[i + 1]["node_type"]

        # ACCT_4 is 6 hops away -> unreachable under max_hops=4.
        p_far = find_bounded_bipartite_paths(con, "ACCT_1", "ACCT_4", max_hops=4)
        assert p_far["paths"] == []
        assert p_far["shortest_hops"] is None

        # Max hops > 4 rejected loudly.
        with pytest.raises(ValueError, match="max_hops"):
            find_bounded_bipartite_paths(con, "ACCT_1", "ACCT_2", max_hops=5)

        # Invalid identifier rejected loudly.
        with pytest.raises(ValueError, match="Invalid|format"):
            find_bounded_bipartite_paths(con, "BAD_ID", "ACCT_2")

        # Strict node/edge cap triggers truncation flag.
        capped = find_bounded_bipartite_paths(
            con, "ACCT_1", "ACCT_3", max_hops=4, max_nodes=2, max_edges=2
        )
        assert capped["truncated"] is True
    finally:
        con.close()
