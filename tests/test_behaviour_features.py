"""Unit, hand-calculated, leakage, and mock tests for Phase 2 behavioural features."""

import numpy as np
import pandas as pd
import pytest

from aml import aml_data, behaviour_features, graph_features


def _row(tx_id, ts, src, dst, amt_paid, pay_cur="US Dollar", amt_rec=None, rec_cur=None,
         from_bank="1", to_bank="1"):
    return {
        "tx_id": tx_id,
        "ts": pd.Timestamp(ts),
        "from_bank": from_bank,
        "from_account": src,
        "to_bank": to_bank,
        "to_account": dst,
        "amount": float(amt_paid),
        "amount_paid": float(amt_paid),
        "payment_currency": pay_cur,
        "amount_received": float(amt_paid if amt_rec is None else amt_rec),
        "receiving_currency": pay_cur if rec_cur is None else rec_cur,
        "is_laundering": 0,
    }


def test_empty_dataframe_returns_all_behaviour_columns():
    empty = pd.DataFrame(columns=[
        "ts", "from_bank", "from_account", "to_bank", "to_account",
        "amount", "amount_paid", "payment_currency",
        "amount_received", "receiving_currency", "is_laundering",
    ])
    out, cols = behaviour_features.behavioural_features(empty)
    assert out.empty
    assert cols == behaviour_features.BEHAVIOUR_FEATURE_COLS
    assert set(cols) <= set(out.columns)


def test_single_transaction_marks_new_account_distinct_from_dormant():
    df = pd.DataFrame([_row(1, "2022-09-01 00:00", "A", "B", 100.0)])
    out, cols = behaviour_features.behavioural_features(df)
    r = out.iloc[0]
    assert len(cols) == 14
    assert r["src_hours_since_prev_log"] == pytest.approx(-1.0)
    assert r["dst_hours_since_prev_log"] == pytest.approx(-1.0)
    assert r["src_out_velocity_ratio"] == 0.0
    assert r["dst_in_velocity_ratio"] == 0.0
    assert r["src_post_dormancy_burst_1d"] == 0.0
    assert r["dst_amt_log_mad_z"] == 0.0
    assert r["src_amt_log_mad_z"] == 0.0
    assert r["dst_in_unique_senders_3d"] == 0.0
    assert r["src_out_unique_rcvr_3d"] == 0.0


def test_same_timestamp_transactions_do_not_leak():
    t0 = "2022-09-01 10:00"
    df = pd.DataFrame([
        _row(1, t0, "B", "A", 100.0),
        _row(2, t0, "C", "A", 200.0),
        _row(3, t0, "A", "D", 300.0),
    ])
    out, _ = behaviour_features.behavioural_features(df)
    assert (out["dst_in_burst_1d"] == 0.0).all()
    assert (out["src_out_burst_1d"] == 0.0).all()
    assert (out["dst_in_unique_senders_3d"] == 0.0).all()
    assert (out["src_out_unique_rcvr_3d"] == 0.0).all()
    assert (out["src_hours_since_prev_log"] == -1.0).all()
    assert (out["dst_hours_since_prev_log"] == -1.0).all()


def test_dormancy_and_post_dormancy_burst_hand_calculated():
    # A sends at Day 0, sleeps 10 days (> 7d dormancy), then sends at Day 10 00:00, 00:30, 01:00.
    df = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "A", "X1", 50.0),
        _row(2, "2022-09-11 00:00", "A", "X2", 500.0),
        _row(3, "2022-09-11 00:30", "A", "X3", 500.0),
        _row(4, "2022-09-11 01:00", "A", "X4", 500.0),
    ])
    out, _ = behaviour_features.behavioural_features(df, dormancy_days=7.0)
    by_id = out.set_index("tx_id")

    assert by_id.loc[1, "src_hours_since_prev_log"] == pytest.approx(-1.0)
    assert by_id.loc[2, "src_hours_since_prev_log"] == pytest.approx(np.log1p(240.0), rel=1e-5)
    # Row 2 itself has no strictly prior reactivation event in [ts - 1D, ts).
    assert by_id.loc[2, "src_post_dormancy_burst_1d"] == 0.0
    # Row 3 sees row 2 (reactivation) in [ts - 1D, ts) -> count 1.
    assert by_id.loc[3, "src_post_dormancy_burst_1d"] == pytest.approx(1.0)
    # Row 4 sees rows 2 and 3 in [ts - 1D, ts) -> count 2.
    assert by_id.loc[4, "src_post_dormancy_burst_1d"] == pytest.approx(2.0)


def test_velocity_ratio_separates_sudden_burst_from_steady_volume():
    # Steady hub: 1 outflow/day for 14 days -> rate_1d = 1, rate_14d = 1 -> ratio = 1.0
    rows = []
    tid = 1
    for day in range(15):
        rows.append(_row(tid, f"2022-09-{day + 1:02d} 12:00", "STEADY", f"C{day}", 100.0))
        tid += 1
    # Burst account: 1 outflow on Day 0, then 6 outflows within 6 hours on Day 14.
    rows.append(_row(tid, "2022-09-01 12:00", "BURST", "B0", 100.0))
    tid += 1
    for hr in range(6):
        rows.append(_row(tid, f"2022-09-15 {hr:02d}:00", "BURST", f"B{hr + 1}", 100.0))
        tid += 1
    burst_last_id = tid - 1

    out, _ = behaviour_features.behavioural_features(pd.DataFrame(rows))
    by_id = out.set_index("tx_id")
    steady_last = by_id.loc[15, "src_out_velocity_ratio"]
    burst_last = by_id.loc[burst_last_id, "src_out_velocity_ratio"]
    # Hand calc for STEADY day 14: 1 tx in 1D, 14 in 14D -> (1+0.1)/(1+0.1) = 1.0
    assert steady_last == pytest.approx(1.0, rel=1e-5)
    # Hand calc for BURST last: 5 in 1D, 6 in 14D -> (5 + 0.1) / (6/14 + 0.1) ~ 9.65
    expected_burst = (5.0 + 0.1) / (6.0 / 14.0 + 0.1)
    assert burst_last == pytest.approx(expected_burst, rel=1e-4)
    assert burst_last > 5.0 * steady_last


def test_rolling_mad_zscore_hand_calculated_and_currency_isolated():
    # Receiver A gets 3 identical USD inflows (100.0), then 1 huge USD inflow (10000.0),
    # then 1 Yen inflow (50000.0) that must NOT mix with USD history.
    df = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "S1", "A", 100.0, pay_cur="US Dollar"),
        _row(2, "2022-09-01 01:00", "S2", "A", 100.0, pay_cur="US Dollar"),
        _row(3, "2022-09-01 02:00", "S3", "A", 100.0, pay_cur="US Dollar"),
        _row(4, "2022-09-01 03:00", "S4", "A", 10000.0, pay_cur="US Dollar"),
        _row(5, "2022-09-01 04:00", "S5", "A", 50000.0, pay_cur="Yen"),
    ])
    out, _ = behaviour_features.behavioural_features(df)
    by_id = out.set_index("tx_id")

    # Fewer than 3 prior USD inflows for rows 1..3 -> 0.0.
    assert by_id.loc[1, "dst_amt_log_mad_z"] == 0.0
    assert by_id.loc[2, "dst_amt_log_mad_z"] == 0.0
    assert by_id.loc[3, "dst_amt_log_mad_z"] == 0.0
    # Row 4: median=log1p(100), MAD=0 -> scale floor 0.25, clipped to 10.0.
    raw_z = (np.log1p(10000.0) - np.log1p(100.0)) / 0.25
    assert by_id.loc[4, "dst_amt_log_mad_z"] == pytest.approx(min(raw_z, 10.0), rel=1e-5)
    # Row 5: first Yen inflow -> 0 prior Yen history -> 0.0 (USD history excluded).
    assert by_id.loc[5, "dst_amt_log_mad_z"] == 0.0


def test_unique_counterparties_3d_handles_repeats_and_expiry():
    df = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "S1", "A", 10.0),
        _row(2, "2022-09-01 01:00", "S1", "A", 10.0),  # repeat S1
        _row(3, "2022-09-01 02:00", "S2", "A", 10.0),
        _row(4, "2022-09-04 01:00", "S3", "A", 10.0),  # S1 still active from 01:00 (3D exact)
        _row(5, "2022-09-04 01:01", "S4", "A", 10.0),  # S1 expired (01:00 < 01:01 - 3D)
    ])
    out, _ = behaviour_features.behavioural_features(df, balance_window="3D")
    by_id = out.set_index("tx_id")

    assert by_id.loc[1, "dst_in_unique_senders_3d"] == 0.0
    assert by_id.loc[2, "dst_in_unique_senders_3d"] == 1.0  # {S1}
    assert by_id.loc[3, "dst_in_unique_senders_3d"] == 1.0  # {S1} (deduped!)
    assert by_id.loc[4, "dst_in_unique_senders_3d"] == 2.0  # {S1, S2}
    assert by_id.loc[5, "dst_in_unique_senders_3d"] == 2.0  # {S2, S3} (S1 expired!)


def test_cross_currency_and_cross_bank_flags_and_receiving_mad_z():
    df = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "S1", "B", 1.0, "US Dollar", 140.0, "Yen", "1", "2"),
        _row(2, "2022-09-01 01:00", "S2", "B", 140.0, "Yen", 140.0, "Yen", "2", "2"),
        _row(3, "2022-09-01 02:00", "S3", "B", 140.0, "Yen", 140.0, "Yen", "2", "2"),
        _row(4, "2022-09-01 03:00", "S4", "B", 14000.0, "Yen", 14000.0, "Yen", "2", "2"),
    ])
    out, _ = behaviour_features.behavioural_features(df)
    by_id = out.set_index("tx_id")

    assert by_id.loc[1, "is_cross_currency"] == 1.0
    assert by_id.loc[1, "is_cross_bank"] == 1.0
    assert by_id.loc[2, "is_cross_currency"] == 0.0
    assert by_id.loc[2, "is_cross_bank"] == 0.0
    # Row 4 sees 3 prior Yen receipts (row 1 credited in Yen via receiving_currency).
    expected_z = min((np.log1p(14000.0) - np.log1p(140.0)) / 0.25, 10.0)
    assert by_id.loc[4, "dst_amt_log_mad_z"] == pytest.approx(expected_z, rel=1e-5)


def test_balance_shift_detects_role_change():
    # A only receives on days 0..5 (bal_long = +1), then suddenly sends 5 times on day 6.
    rows = [_row(i + 1, f"2022-09-0{i + 1} 12:00", f"S{i}", "A", 100.0) for i in range(6)]
    for j in range(5):
        rows.append(_row(10 + j, f"2022-09-07 {j:02d}:00", "A", f"D{j}", 100.0))
    rows.append(_row(20, "2022-09-07 06:00", "Z", "A", 100.0))
    out, _ = behaviour_features.behavioural_features(pd.DataFrame(rows))
    r20 = out[out["tx_id"] == 20].iloc[0]
    # 3D window [Sep 4 06:00, Sep 7 06:00): 3 in (Sep 4,5,6), 5 out (Sep 7) -> (3-5)/9 = -2/9
    # 14D window: 6 in, 5 out -> (6-5)/12 = +1/12 -> abs diff = 11/36 ~ 0.3056
    assert r20["dst_in_out_balance_shift"] == pytest.approx(abs(-2.0 / 9.0 - 1.0 / 12.0), rel=1e-4)


def test_behaviour_features_row_order_invariant_and_no_future_leakage():
    t0 = "2022-09-01 09:00"
    t1 = "2022-09-01 09:00"
    t2 = "2022-09-01 10:00"
    t3 = "2022-09-10 10:00"
    t4 = "2022-09-10 10:30"
    df = pd.DataFrame([
        _row(1, t0, "B", "A", 10.0),
        _row(2, t1, "C", "A", 50.0),
        _row(3, t2, "A", "D", 40.0),
        _row(4, t3, "B", "A", 200.0),
        _row(5, t4, "A", "E", 190.0),
    ])
    full, cols = behaviour_features.behavioural_features(df)
    rev, _ = behaviour_features.behavioural_features(df.iloc[::-1].reset_index(drop=True))
    a = full.sort_values("tx_id")[cols].reset_index(drop=True)
    b = rev.sort_values("tx_id")[cols].reset_index(drop=True)
    assert np.allclose(a.to_numpy(), b.to_numpy())

    # Strict prefix guard: removing rows at strictly later timestamps cannot change earlier rows.
    prefix_df = df[df["ts"] <= pd.Timestamp(t2)].copy()
    pref, _ = behaviour_features.behavioural_features(prefix_df)
    f_early = full[full["ts"] <= pd.Timestamp(t2)].sort_values("tx_id")[cols].reset_index(drop=True)
    p_early = pref.sort_values("tx_id")[cols].reset_index(drop=True)
    assert np.allclose(f_early.to_numpy(), p_early.to_numpy())


def test_behaviour_features_deterministic_and_preserves_baseline_14_features():
    df = aml_data.load_aml_frame(aml_data.realistic_mock_aml_frames(
        n_accounts=200, n_legit=600, n_legit_hubs=2, n_legit_dormant=4,
        n_fan_in=2, n_fan_out=2, n_chains=2, n_cycles=2,
        n_scatter_gather=1, n_gather_scatter=1, n_bipartite=1,
        n_dormant_mules=2, seed=9,
    ))
    b1, bcols1 = behaviour_features.behavioural_features(df)
    b2, bcols2 = behaviour_features.behavioural_features(df)
    assert bcols1 == bcols2
    assert np.array_equal(b1[bcols1].to_numpy(), b2[bcols2].to_numpy())

    # Baseline 14 feature names remain untouched.
    assert len(graph_features.FEATURE_COLS) == 14
    assert set(graph_features.FEATURE_COLS).isdisjoint(set(bcols1))


def test_realistic_mock_generator_coverage_and_backward_compat():
    raw = aml_data.realistic_mock_aml_frames(
        n_accounts=300, n_legit=1000, n_legit_hubs=3, n_legit_dormant=5,
        n_fan_in=2, n_fan_out=2, n_chains=2, n_cycles=2,
        n_scatter_gather=2, n_gather_scatter=2, n_bipartite=2,
        n_dormant_mules=2, cross_currency_prob=0.25, seed=7,
    )
    df = aml_data.load_aml_frame(raw)
    patterns = set(df.loc[df["is_laundering"] == 1, "pattern"])
    assert {
        "fan_in", "fan_out", "chain", "cycle",
        "scatter_gather", "gather_scatter", "bipartite",
    } <= patterns
    # Cross-currency transfers present
    assert (df["payment_currency"] != df["receiving_currency"]).any()
    # Minute-level timestamp ties present
    assert df["ts"].duplicated().any()
    # Steady high-volume hubs exist (max total degree >> ordinary background)
    deg = pd.concat([df["from_account"], df["to_account"]]).value_counts()
    assert deg.max() >= 150
    # Existing mock_aml_frames remains backward compatible
    old_raw = aml_data.mock_aml_frames(seed=7)
    old_patterns = set(old_raw.loc[old_raw["Is Laundering"] == 1, "Pattern"])
    assert {"fan_in", "fan_out", "chain", "cycle", "scatter_gather"} <= old_patterns


def test_cross_bank_and_currency_normalisation_and_null_handling():
    df = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "A", "B", 10.0, "euro", 10.0, " Euro ", "0012", "12"),
    ])
    out, _ = behaviour_features.behavioural_features(df)
    assert out.loc[0, "is_cross_bank"] == 0.0
    assert out.loc[0, "is_cross_currency"] == 0.0

    bad_bank = pd.DataFrame([
        _row(1, "2022-09-01 00:00", "A", "B", 10.0, from_bank=None, to_bank="12"),
    ])
    with pytest.raises(ValueError, match="from_bank"):
        behaviour_features.behavioural_features(bad_bank)


def test_zero_amount_mad_zscore_uses_floor_scale():
    rows = [_row(i + 1, f"2022-09-01 0{i}:00", f"S{i}", "Z", a)
            for i, a in enumerate([0.0, 0.0, 0.0, 0.0, 100.0])]
    out, _ = behaviour_features.behavioural_features(pd.DataFrame(rows))
    assert out["dst_amt_log_mad_z"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 10.0])


def test_future_amount_mutation_never_changes_past_features():
    df = aml_data.load_aml_frame(aml_data.realistic_mock_aml_frames(
        n_accounts=300, n_legit=1000, n_legit_hubs=2, seed=7,
    ))
    t_cut = df["ts"].quantile(0.5)
    f_orig, cols = behaviour_features.behavioural_features(df)
    df_mut = df.copy()
    fut = df_mut["ts"] > t_cut
    for col in ("amount", "amount_paid", "amount_received"):
        df_mut.loc[fut, col] = df_mut.loc[fut, col] * 999.0
    f_mut, _ = behaviour_features.behavioural_features(df_mut)
    assert np.allclose(
        f_orig[f_orig["ts"] <= t_cut][cols].to_numpy(),
        f_mut[f_mut["ts"] <= t_cut][cols].to_numpy(),
    )


def test_realistic_mock_amounts_overlap_and_are_reproducible():
    r1 = aml_data.realistic_mock_aml_frames(n_accounts=400, n_legit=2000, seed=19)
    r2 = aml_data.realistic_mock_aml_frames(n_accounts=400, n_legit=2000, seed=19)
    assert r1.equals(r2)
    df = aml_data.load_aml_frame(r1)
    legit_p95 = df.loc[df["is_laundering"] == 0, "amount"].quantile(0.95)
    laund_p05 = df.loc[df["is_laundering"] == 1, "amount"].quantile(0.05)
    # Legitimate upper tail must overlap laundering lower tail so amount alone is insufficient.
    assert legit_p95 > laund_p05


def test_receiver_and_sender_mirror_features_hand_calculated():
    rows = []
    tid = 1
    # Steady receiver gets 1 inflow/day for 14 days, plus sender sends 3 distinct receivers.
    for day in range(15):
        rows.append(_row(tid, f"2022-09-{day + 1:02d} 12:00", "ORIG", "RCV", 100.0))
        tid += 1
    # Receiver RCV2 gets dormant gap then inflow; ORIG sends to D1, D2, D3 in 1 day.
    rows.append(_row(tid, "2022-09-01 00:00", "X", "RCV2", 50.0))
    tid += 1
    rows.append(_row(tid, "2022-09-12 00:00", "Y", "RCV2", 50.0))
    tid += 1
    rows.append(_row(tid, "2022-09-15 13:00", "ORIG", "D1", 10.0))
    tid += 1
    rows.append(_row(tid, "2022-09-15 14:00", "ORIG", "D2", 10.0))
    tid += 1
    rows.append(_row(tid, "2022-09-15 15:00", "ORIG", "D2", 10.0))  # repeat D2
    tid += 1
    rows.append(_row(tid, "2022-09-15 16:00", "ORIG", "D3", 10.0))
    last_id = tid

    out, _ = behaviour_features.behavioural_features(pd.DataFrame(rows))
    by_id = out.set_index("tx_id")

    assert by_id.loc[15, "dst_in_burst_1d"] == pytest.approx(1.0)
    assert by_id.loc[15, "dst_in_velocity_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert by_id.loc[17, "dst_hours_since_prev_log"] == pytest.approx(np.log1p(11 * 24.0), rel=1e-5)
    # Before last_id (15 16:00), ORIG sent to {RCV, D1, D2} in trailing 3D -> 3 distinct receivers.
    assert by_id.loc[last_id, "src_out_unique_rcvr_3d"] == pytest.approx(3.0)


def test_sender_mad_zscore_and_capped_tail_with_dense_ties():
    base = pd.Timestamp("2022-09-01 00:00")
    rows = []
    # 60 prior outflows across tied timestamps (20 at 10.0, 40 at 100.0) -> tail K=50 sees
    # 10 tens + 40 hundreds -> median is log1p(100), NOT mixed.
    tid = 1
    for _ in range(20):
        rows.append(_row(tid, base, "S", "D", 10.0))
        tid += 1
    for _ in range(40):
        rows.append(_row(tid, base + pd.Timedelta(hours=1), "S", "D", 100.0))
        tid += 1
    probe_id = tid
    rows.append(_row(probe_id, base + pd.Timedelta(hours=2), "S", "D", 100.0))

    df = pd.DataFrame(rows)
    out1, cols = behaviour_features.behavioural_features(df)
    out2, _ = behaviour_features.behavioural_features(df.iloc[::-1].reset_index(drop=True))
    assert out1.set_index("tx_id").loc[probe_id, "src_amt_log_mad_z"] == pytest.approx(0.0)
    assert np.allclose(
        out1.sort_values("tx_id")[cols].to_numpy(),
        out2.sort_values("tx_id")[cols].to_numpy(),
    )


def test_invalid_windows_and_dormancy_raise():
    df = pd.DataFrame([_row(1, "2022-09-01 00:00", "A", "B", 10.0)])
    with pytest.raises(ValueError, match="Windows must satisfy"):
        behaviour_features.behavioural_features(df, short_window="5D", balance_window="3D")
    with pytest.raises(ValueError, match="dormancy_days"):
        behaviour_features.behavioural_features(df, dormancy_days=0.0)


def test_p05_and_behaviour_features_combine_cleanly_across_seeds():
    for seed in (3, 17):
        df = aml_data.load_aml_frame(aml_data.realistic_mock_aml_frames(
            n_accounts=250, n_legit=700, n_legit_hubs=2, n_legit_dormant=4,
            n_fan_in=2, n_fan_out=2, n_chains=2, n_cycles=2,
            n_scatter_gather=1, n_gather_scatter=1, n_bipartite=1,
            n_dormant_mules=2, seed=seed,
        ))
        pf, pcols = graph_features.prior_features(df)
        bf, bcols = behaviour_features.behavioural_features(df)
        assert len(pf) == len(bf)
        assert pf["ts"].equals(bf["ts"])
        combined = pd.concat([pf, bf[bcols]], axis=1)
        all_cols = pcols + bcols
        assert len(all_cols) == 28
        assert not combined[all_cols].isna().any().any()
        assert np.isfinite(combined[all_cols].to_numpy()).all()


def test_extreme_single_account_and_many_low_activity_accounts():
    rng = np.random.default_rng(12)
    base = pd.Timestamp("2022-09-01")
    # 200 low-activity accounts + 1 high-activity hub (600 txns)
    rows = [
        _row(i, base + pd.Timedelta(minutes=i * 5), f"LO_A_{i}", f"LO_B_{i}", 50.0)
        for i in range(200)
    ]
    for j in range(600):
        rows.append(_row(
            200 + j,
            base + pd.Timedelta(minutes=int(rng.integers(0, 14 * 1440))),
            "HUB",
            f"CP_{j % 40}",
            float(rng.uniform(20.0, 200.0)),
        ))
    out, cols = behaviour_features.behavioural_features(pd.DataFrame(rows))
    assert not out[cols].isna().any().any()
    assert np.isfinite(out[cols].to_numpy()).all()
    lo_rows = out[out["from_account"].str.startswith("LO_A_")]
    assert (lo_rows["src_hours_since_prev_log"] == -1.0).all()
    hub_rows = out[out["from_account"] == "HUB"]
    assert (hub_rows["src_hours_since_prev_log"] >= -1.0).all()
