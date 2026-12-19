"""Regression tests for robust, currency-safe account risk aggregation."""

import numpy as np
import pandas as pd

from aml import scoring


def _tx(ts_list, srcs, dsts, amts, curs=None):
    data = {
        "ts": ts_list,
        "from_account": srcs,
        "to_account": dsts,
        "amount": amts,
        "is_laundering": [0] * len(ts_list),
    }
    if curs is not None:
        data["payment_currency"] = curs
    return pd.DataFrame(data)


def test_single_spike_does_not_dominate_multiple_suspicious():
    base = pd.Timestamp("2022-09-01 00:00:00")
    ts = [base + pd.Timedelta(hours=i) for i in range(6)]
    df = _tx(
        ts,
        srcs=["ONE", "MULE", "MULE", "MULE", "MULE", "MULE"],
        dsts=["X1", "D1", "D2", "D3", "D4", "D5"],
        amts=[500.0] * 6,
        curs=["US Dollar"] * 6,
    )
    scores = np.array([0.95, 0.90, 0.88, 0.85, 0.82, 0.80])
    risk = scoring.account_risk(df, scores).set_index("account")
    assert risk.loc["MULE", "risk"] > risk.loc["ONE", "risk"]
    assert risk.loc["ONE", "max_tx_risk"] == 0.95
    assert risk.loc["MULE", "elevated_tx_cnt"] == 5


def test_high_volume_legit_with_one_noisy_tx_ranks_below_mule():
    base = pd.Timestamp("2022-09-01 00:00:00")
    rows_ts, rows_s, rows_d, rows_a, rows_sc = [], [], [], [], []
    for i in range(40):
        rows_ts.append(base + pd.Timedelta(hours=i * 6))
        rows_s.append("LEGIT_HUB")
        rows_d.append(f"CUST_{i}")
        rows_a.append(1000.0)
        rows_sc.append(0.95 if i == 0 else 0.02)
    for i in range(6):
        rows_ts.append(base + pd.Timedelta(hours=i))
        rows_s.append(f"SRC_{i}")
        rows_d.append("MULE_HUB")
        rows_a.append(500.0)
        rows_sc.append(0.88)
    df = _tx(rows_ts, rows_s, rows_d, rows_a, curs=["Euro"] * len(rows_ts))
    q = scoring.account_queue(df, np.array(rows_sc), top=10).set_index("account")
    assert q.loc["MULE_HUB", "priority"] > q.loc["LEGIT_HUB", "priority"]
    assert q.loc["MULE_HUB", "risk"] > q.loc["LEGIT_HUB", "risk"]


def test_single_transaction_concentration_is_zero():
    base = pd.Timestamp("2022-09-01 00:00:00")
    df = _tx([base], ["SOLO"], ["PEER"], [1000.0], curs=["US Dollar"])
    q = scoring.account_queue(df, np.array([0.8]), top=5).set_index("account")
    assert q.loc["SOLO", "concentration"] == 0.0


def test_mixed_currency_account_keeps_value_uncombined():
    base = pd.Timestamp("2022-09-01 00:00:00")
    df = _tx(
        [base, base + pd.Timedelta(minutes=10)],
        ["B", "C"],
        ["MIX", "MIX"],
        [100.0, 10000.0],
        curs=["US Dollar", "Yen"],
    )
    q = scoring.account_queue(df, np.array([0.7, 0.7]), top=5).set_index("account")
    assert q.loc["MIX", "primary_currency"] == "MIXED"
    assert np.isnan(q.loc["MIX", "value_moved"])
    assert np.isfinite(q.loc["MIX", "priority"])


def test_account_ranking_is_reproducible():
    base = pd.Timestamp("2022-09-01 00:00:00")
    df = _tx(
        [base, base + pd.Timedelta(hours=1), base + pd.Timedelta(hours=2)],
        ["A", "B", "C"],
        ["X", "Y", "Z"],
        [100.0, 100.0, 100.0],
        curs=["Euro", "Euro", "Euro"],
    )
    scores = np.array([0.6, 0.6, 0.6])
    q1 = scoring.account_queue(df, scores, top=6)
    q2 = scoring.account_queue(df, scores, top=6)
    assert q1["account"].tolist() == q2["account"].tolist()
    assert np.array_equal(q1["priority"].to_numpy(), q2["priority"].to_numpy())


def test_mixed_currency_account_is_not_penalised_vs_single_currency():
    base = pd.Timestamp("2022-09-01 00:00:00")
    ts = [base + pd.Timedelta(hours=i) for i in range(4)]
    df = _tx(
        ts,
        srcs=["S1", "S2", "S3", "S4"],
        dsts=["SINGLE", "SINGLE", "MIXED", "MIXED"],
        amts=[50000.0, 50000.0, 50000.0, 50000.0],
        curs=["US Dollar", "US Dollar", "US Dollar", "Euro"],
    )
    q = scoring.account_queue(df, np.array([0.8, 0.8, 0.8, 0.8]), top=10).set_index("account")
    assert q.loc["MIXED", "primary_currency"] == "MIXED"
    assert np.isnan(q.loc["MIXED", "value_moved"])
    # Neutral cohort-median boost keeps identical-risk mixed-currency accounts near
    # single-currency peers instead of dropping to a raw 1.0 value penalty.
    assert q.loc["MIXED", "priority"] > 0.90 * q.loc["SINGLE", "priority"]
    assert q.loc["MIXED", "priority"] <= q.loc["SINGLE", "priority"]
