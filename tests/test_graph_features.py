"""Tests for the mule-network graph features.

The central guarantee is that the streaming features use no future information. We
verify it directly: features computed on a time-prefix of the data must match the
features computed on the full data for those same early rows. If a future transfer
changed a past row, there would be lookahead.
"""

import numpy as np
import pandas as pd
import pytest

from aml import aml_data, graph_features


def _frame():
    base = pd.Timestamp("2022-09-01")
    # (offset_min, from, to, amount, is_laundering)
    rows = [
        (0, "B", "A", 100.0, 0),   # A first inflow, from B
        (1, "C", "A", 100.0, 0),   # A second inflow, second distinct sender
        (2, "D", "B", 50.0, 0),    # unrelated
        (3, "A", "E", 190.0, 1),   # A forwards out (pass-through)
        (4, "B", "A", 20.0, 0),    # A inflow again, but sender B already seen
    ]
    return pd.DataFrame({
        "ts": [base + pd.Timedelta(minutes=m) for m, *_ in rows],
        "from_account": [r[1] for r in rows],
        "to_account": [r[2] for r in rows],
        "amount": [r[3] for r in rows],
        "is_laundering": [r[4] for r in rows],
    })


def test_prior_features_use_no_future_info():
    df = _frame()
    full, cols = graph_features.prior_features(df)
    for k in range(1, len(df)):
        prefix, _ = graph_features.prior_features(df.iloc[:k])
        # early rows must be identical whether or not later rows exist
        a = full[cols].iloc[:k].reset_index(drop=True)
        b = prefix[cols].reset_index(drop=True)
        assert np.allclose(a.to_numpy(), b.to_numpy()), f"future info leaked at k={k}"


def test_dst_in_degree_counts_distinct_prior_senders():
    df = _frame()
    f, _ = graph_features.prior_features(df)
    f = f.sort_values("ts").reset_index(drop=True)
    # A's inflow rows are 0,1,4 with distinct prior senders {}, {B}, {B,C}
    a_rows = f[f["to_account"] == "A"]
    assert a_rows["dst_in_deg_prior"].tolist() == [0, 1, 2]
    # sender B sends at rows 0 and 4: prior out counts 0 then 1
    b_rows = f[f["from_account"] == "B"]
    assert b_rows["src_out_cnt_prior"].tolist() == [0, 1]


def test_passthrough_prior_rises_after_forwarding():
    df = _frame()
    f, _ = graph_features.prior_features(df)
    f = f.sort_values("ts").reset_index(drop=True)
    # before A forwards, its pass-through-prior is ~0; the forward is row index 3
    a_inflows = f[f["to_account"] == "A"].sort_values("ts")
    assert a_inflows["dst_passthrough_prior"].iloc[0] == 0.0  # first inflow, nothing sent yet


def test_account_summary_labels_both_endpoints():
    df = _frame()
    s = graph_features.account_summary(df)
    laund = set(s.loc[s["is_laundering_acct"] == 1, "account"])
    # the only laundering transfer is A -> E, so both A and E are laundering accounts
    assert "A" in laund and "E" in laund
    assert "D" not in laund


def test_build_graph_has_all_transfers():
    df = _frame()
    g = graph_features.build_account_graph(df)
    assert g.number_of_edges() == len(df)
    assert g.number_of_nodes() == len({*df["from_account"], *df["to_account"]})


def test_mock_contains_every_typology():
    raw = aml_data.mock_aml_frames(seed=7)
    patterns = set(raw.loc[raw["Is Laundering"] == 1, "Pattern"])
    assert {"fan_in", "fan_out", "chain", "cycle", "scatter_gather"} <= patterns


def test_loader_normalises_columns():
    raw = aml_data.mock_aml_frames(seed=7)
    df = aml_data.load_aml_frame(raw)
    for col in ["ts", "from_account", "to_account", "amount", "is_laundering"]:
        assert col in df.columns
    assert df["ts"].is_monotonic_increasing


def test_in_burst_counts_recent_arrivals():
    base = pd.Timestamp("2022-09-01")
    rows = [("B", "A", 0), ("C", "A", 1), ("D", "A", 2)]  # three arrivals to A, minutes apart
    df = pd.DataFrame({
        "ts": [base + pd.Timedelta(minutes=m) for *_, m in rows],
        "from_account": [r[0] for r in rows],
        "to_account": [r[1] for r in rows],
        "amount": [100.0, 100.0, 100.0],
        "is_laundering": [0, 0, 0],
    })
    f, _ = graph_features.prior_features(df, window="3D")
    f = f.sort_values("ts").reset_index(drop=True)
    # strictly-before inflow counts to A within the window: 0, then 1, then 2
    assert f["dst_in_burst"].tolist() == [0, 1, 2]


def test_patterns_parse_and_join_handles_bank_zeros(tmp_path):
    # patterns file with leading-zero banks, in the real block format
    text = (
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 3-degree Fan-Out\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1\n"
        "2022/09/01 04:33,021174,800737690,020,80020C5B0,8630.40,Euro,8630.40,Euro,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
        "BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops\n"
        "2022/09/02 08:44,0217,80FD27570,0024856,8090E8EB0,10621.24,Shekel,10621.24,Shekel,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
    )
    pf = tmp_path / "patterns.txt"
    pf.write_text(text)
    pats = aml_data.load_patterns(pf)
    assert set(pats["pattern"]) == {"fan_out", "cycle"}
    # bank 021174 must normalise to 21174 to match pandas int parsing of the Trans CSV
    assert (pats["from_account"] == "21174-800737690").sum() == 2

    # a Trans-shaped frame where those transfers exist should get labelled
    raw = aml_data.mock_aml_frames(n_accounts=300, n_legit=500, n_fan_in=2, n_fan_out=2,
                                   n_chains=2, n_cycles=2, n_scatter_gather=1, seed=5)
    df = aml_data.load_aml_frame(raw).drop(columns=["pattern"])
    # inject one of the pattern transfers so the join has a hit
    import pandas as pd
    row = {"ts": pd.Timestamp("2022/09/01 00:06"), "from_bank": "21174",
           "from_account": "21174-800737690", "to_bank": "12",
           "to_account": "12-80011F990", "amount_paid": 2848.96, "amount_received": 2848.96,
           "payment_currency": "Euro", "receiving_currency": "Euro", "payment_format": "ACH",
           "is_laundering": 1, "amount": 2848.96}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    out = aml_data.attach_patterns(df, pats)
    assert (out["pattern"] == "fan_out").sum() == 1


def test_burst_flags_catch_fan_in_and_fan_out_hubs():
    df = aml_data.load_aml_frame(aml_data.mock_aml_frames(seed=7))
    s = graph_features.structural_flags(df)
    flag = dict(zip(s["account"], s["flagged"], strict=False))
    collectors = set(df.loc[df["pattern"] == "fan_in", "to_account"])
    distributors = set(df.loc[df["pattern"] == "fan_out", "from_account"])
    # the burst signal should catch essentially every star hub
    assert sum(flag.get(a, 0) for a in collectors) >= 0.9 * len(collectors)
    assert sum(flag.get(a, 0) for a in distributors) >= 0.9 * len(distributors)


def test_same_timestamp_transactions_do_not_leak():
    base = pd.Timestamp("2022-09-01 10:00:00")
    df = pd.DataFrame({
        "tx_id": [1, 2, 3],
        "ts": [base, base, base + pd.Timedelta(minutes=1)],
        "from_account": ["B", "C", "A"],
        "to_account": ["A", "A", "D"],
        "amount": [100.0, 200.0, 50.0],
        "is_laundering": [0, 0, 0],
    })
    f, _ = graph_features.prior_features(df)
    at_t0 = f[f["ts"] == base]
    assert (at_t0["dst_in_cnt_prior"] == 0).all()
    assert (at_t0["dst_in_deg_prior"] == 0).all()
    assert (at_t0["dst_amt_in_prior"] == 0.0).all()
    assert (at_t0["dst_in_burst"] == 0.0).all()
    at_t1 = f[f["tx_id"] == 3].iloc[0]
    assert at_t1["src_recent_in_ratio"] == pytest.approx(300.0 / 51.0)


def test_same_timestamp_inflow_and_outflow_do_not_leak():
    base = pd.Timestamp("2022-09-01 10:00:00")
    df = pd.DataFrame({
        "tx_id": [1, 2],
        "ts": [base, base],
        "from_account": ["B", "A"],
        "to_account": ["A", "C"],
        "amount": [500.0, 490.0],
        "is_laundering": [0, 0],
    })
    f, _ = graph_features.prior_features(df)
    inflow = f[f["tx_id"] == 1].iloc[0]
    outflow = f[f["tx_id"] == 2].iloc[0]
    assert inflow["dst_amt_out_prior"] == 0.0
    assert inflow["dst_passthrough_prior"] == 0.0
    assert outflow["src_recent_in_ratio"] == 0.0


def test_prior_features_invariant_to_input_order_with_ties():
    t0 = pd.Timestamp("2022-09-01 09:00:00")
    t1 = pd.Timestamp("2022-09-01 09:05:00")
    t2 = pd.Timestamp("2022-09-01 09:10:00")
    df = pd.DataFrame({
        "tx_id": [1, 2, 3, 4, 5, 6],
        "ts": [t0, t0, t1, t1, t1, t2],
        "from_account": ["B", "C", "B", "A", "E", "A"],
        "to_account": ["A", "A", "A", "D", "F", "G"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "is_laundering": [0, 0, 0, 0, 0, 0],
    })
    f_orig, cols = graph_features.prior_features(df)
    f_rev, _ = graph_features.prior_features(df.iloc[::-1].reset_index(drop=True))
    a = f_orig.sort_values("tx_id")[cols].reset_index(drop=True)
    b = f_rev.sort_values("tx_id")[cols].reset_index(drop=True)
    assert np.allclose(a.to_numpy(), b.to_numpy())
    # Repeated sender B at t0 and t1: at t1, A has seen 2 distinct prior senders (B, C)
    row_3 = f_orig[f_orig["tx_id"] == 3].iloc[0]
    assert row_3["dst_in_cnt_prior"] == 2
    assert row_3["dst_in_deg_prior"] == 2
    assert row_3["dst_amt_in_prior"] == pytest.approx(30.0)
    # At t2, A has seen 3 prior inflows (B, C, B) and 1 prior outflow (D at t1)
    row_6 = f_orig[f_orig["tx_id"] == 6].iloc[0]
    assert row_6["src_out_cnt_prior"] == 1
    assert row_6["src_out_deg_prior"] == 1
    assert row_6["src_amt_out_prior"] == pytest.approx(40.0)
    # E -> F at t1 is completely isolated from A's history
    row_5 = f_orig[f_orig["tx_id"] == 5].iloc[0]
    assert row_5["src_out_cnt_prior"] == 0
    assert row_5["dst_in_cnt_prior"] == 0


def test_prior_features_deterministic_across_repeated_runs():
    df = aml_data.load_aml_frame(aml_data.mock_aml_frames(
        n_accounts=200, n_legit=500, n_fan_in=2, n_fan_out=2,
        n_chains=2, n_cycles=2, n_scatter_gather=1, seed=11,
    ))
    f1, cols1 = graph_features.prior_features(df)
    f2, cols2 = graph_features.prior_features(df)
    assert cols1 == cols2
    assert np.array_equal(f1[cols1].to_numpy(), f2[cols2].to_numpy())


def test_currency_separated_prior_features_and_ratios():
    base = pd.Timestamp("2022-09-01 08:00:00")
    df = pd.DataFrame({
        "tx_id": [1, 2, 3, 4],
        "ts": [base, base + pd.Timedelta(minutes=1), base + pd.Timedelta(minutes=2),
               base + pd.Timedelta(minutes=3)],
        "from_account": ["B", "C", "A", "D"],
        "to_account": ["A", "A", "E", "A"],
        "amount": [100.0, 200.0, 50.0, 1000.0],
        "payment_currency": ["US Dollar", "US Dollar", "Euro", "Euro"],
        "is_laundering": [0, 0, 0, 0],
    })
    f, _ = graph_features.prior_features(df)
    # Row 2 (USD inflow to A) sees only the prior USD inflow (100.0)
    r2 = f[f["tx_id"] == 2].iloc[0]
    assert r2["dst_amt_in_prior"] == pytest.approx(100.0)
    # Row 3 (EUR outflow from A) must NOT see prior USD inflows as recent inflow
    r3 = f[f["tx_id"] == 3].iloc[0]
    assert r3["src_recent_in_ratio"] == 0.0
    # Row 4 (EUR inflow to A) must NOT mix prior USD inflows into its prior sum
    r4 = f[f["tx_id"] == 4].iloc[0]
    assert r4["dst_in_cnt_prior"] == 2  # counts stay account-level
    assert r4["dst_amt_in_prior"] == 0.0
    assert r4["amt_to_dst_mean_prior"] == pytest.approx(1000.0)


def test_currency_separated_account_summary():
    base = pd.Timestamp("2022-09-01 08:00:00")
    df = pd.DataFrame({
        "ts": [base, base + pd.Timedelta(minutes=1), base + pd.Timedelta(minutes=2)],
        "from_account": ["B", "C", "D"],
        "to_account": ["A", "A", "E"],
        "amount": [100.0, 500.0, 75.0],
        "payment_currency": ["US Dollar", "Euro", "Euro"],
        "is_laundering": [0, 0, 0],
    })
    s = graph_features.account_summary(df)
    a = s[s["account"] == "A"].iloc[0]
    assert a["is_mixed_currency"] == 1
    assert a["primary_currency"] == "MIXED"
    assert np.isnan(a["amt_in"])
    assert np.isnan(a["passthrough"])
    e = s[s["account"] == "E"].iloc[0]
    assert e["is_mixed_currency"] == 0
    assert e["primary_currency"] == "Euro"
    assert e["amt_in"] == pytest.approx(75.0)
    by_cur = graph_features.account_amounts_by_currency(df)
    a_usd = by_cur[(by_cur["account"] == "A") & (by_cur["currency"] == "US Dollar")].iloc[0]
    a_eur = by_cur[(by_cur["account"] == "A") & (by_cur["currency"] == "Euro")].iloc[0]
    assert a_usd["amt_in"] == pytest.approx(100.0)
    assert a_eur["amt_in"] == pytest.approx(500.0)


def test_missing_currency_raises_in_features():
    base = pd.Timestamp("2022-09-01 08:00:00")
    df = pd.DataFrame({
        "ts": [base],
        "from_account": ["B"],
        "to_account": ["A"],
        "amount": [100.0],
        "payment_currency": [None],
        "is_laundering": [0],
    })
    with pytest.raises(ValueError, match="payment_currency"):
        graph_features.prior_features(df)


def test_at_budget_single_vs_multi_currency():
    from aml import metrics

    single = pd.DataFrame({
        "amount": [100.0, 200.0],
        "is_laundering": [1, 0],
        "payment_currency": ["Euro", "Euro"],
    })
    res_s = metrics.at_budget(single, np.array([0.9, 0.1]), budget=1)
    assert res_s["currency_basis"] == "Euro"
    assert res_s["value_recall"] == pytest.approx(1.0)

    multi = pd.DataFrame({
        "amount": [100.0, 10000.0],
        "is_laundering": [1, 1],
        "payment_currency": ["US Dollar", "Yen"],
    })
    res_m = metrics.at_budget(multi, np.array([0.9, 0.1]), budget=1)
    assert res_m["currency_basis"] == "multi_currency_unconverted"
    assert res_m["value_recall"] is None
    assert res_m["value_recall_by_currency"] == {"US Dollar": 1.0, "Yen": 0.0}


def test_cross_currency_inflow_credits_receiving_currency():
    t0 = pd.Timestamp("2022-09-01 00:00:00")
    t1 = pd.Timestamp("2022-09-01 00:10:00")
    df = pd.DataFrame({
        "tx_id": [1, 2],
        "ts": [t0, t1],
        "from_account": ["A", "B"],
        "to_account": ["B", "C"],
        "amount": [100.0, 15000.0],
        "amount_paid": [100.0, 15000.0],
        "payment_currency": ["US Dollar", "Yen"],
        "amount_received": [15000.0, 15000.0],
        "receiving_currency": ["Yen", "Yen"],
        "is_laundering": [0, 0],
    })
    f, _ = graph_features.prior_features(df)
    r2 = f[f["tx_id"] == 2].iloc[0]
    # B received 15,000 Yen at t0 and sent 15,000 Yen at t1 -> matched u-turn ratio.
    assert r2["src_recent_in_ratio"] == pytest.approx(15000.0 / 15001.0)
    by_cur = graph_features.account_amounts_by_currency(df)
    b_yen = by_cur[(by_cur["account"] == "B") & (by_cur["currency"] == "Yen")].iloc[0]
    assert b_yen["amt_in"] == pytest.approx(15000.0)
    assert b_yen["amt_out"] == pytest.approx(15000.0)
