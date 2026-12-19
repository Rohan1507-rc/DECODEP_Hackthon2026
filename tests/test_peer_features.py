"""Comprehensive tests for leakage-safe, LOAO, equal-weight Peer Group Intelligence."""

import numpy as np
import pandas as pd
import pytest

from aml import aml_data, behaviour_features, graph_features, model, peer_features


def _make_row(
    ts: str,
    src: str,
    dst: str,
    amt_paid: float,
    pay_cur: str = "US Dollar",
    amt_rec: float | None = None,
    rec_cur: str | None = None,
    src_cnt: float = 2.0,
    dst_cnt: float = 2.0,
    src_burst: float = 1.0,
    dst_burst: float = 1.0,
    src_vel: float = 1.0,
    dst_vel: float = 1.0,
    src_uniq: float = 1.0,
    dst_uniq: float = 1.0,
    src_gap: float = 2.0,
    is_laundering: int = 0,
) -> dict:
    return {
        "ts": pd.Timestamp(ts),
        "from_account": src,
        "to_account": dst,
        "amount": float(amt_paid),
        "amount_paid": float(amt_paid),
        "payment_currency": pay_cur,
        "amount_received": float(amt_paid if amt_rec is None else amt_rec),
        "receiving_currency": pay_cur if rec_cur is None else rec_cur,
        "src_out_cnt_prior": float(src_cnt),
        "dst_in_cnt_prior": float(dst_cnt),
        "src_out_burst": float(src_burst),
        "dst_in_burst": float(dst_burst),
        "src_out_velocity_ratio": float(src_vel),
        "dst_in_velocity_ratio": float(dst_vel),
        "src_out_unique_rcvr_3d": float(src_uniq),
        "dst_in_unique_senders_3d": float(dst_uniq),
        "src_hours_since_prev_log": float(src_gap),
        "is_laundering": int(is_laundering),
    }


def _build_full_pipeline_frame(seed: int = 7) -> pd.DataFrame:
    df = aml_data.load_aml_frame(aml_data.realistic_mock_aml_frames(
        n_accounts=250, n_legit=900, n_legit_hubs=2, n_legit_dormant=6,
        n_fan_in=3, n_fan_out=3, n_chains=2, n_cycles=2,
        n_scatter_gather=1, n_gather_scatter=1, n_bipartite=1,
        n_dormant_mules=3, seed=seed,
    ))
    pf, _ = graph_features.prior_features(df)
    bf, bcols = behaviour_features.behavioural_features(df)
    return pd.concat([pf, bf[bcols]], axis=1)


def test_future_row_mutation_invariance():
    # Day 1 populates peers; Day 2 is scored; mutating Day 3 wildly must not touch Day 1 or Day 2.
    rows = [_make_row("2022-09-01 10:00", f"S{i}", f"D{i}", 100.0) for i in range(6)]
    rows += [
        _make_row("2022-09-02 10:00", f"S{i}", f"D{i}", 250.0, src_burst=4.0)
        for i in range(3)
    ]
    rows += [_make_row("2022-09-03 10:00", f"S{i}", f"D{i}", 10.0) for i in range(3)]
    df = pd.DataFrame(rows)
    df_mut = df.copy()
    fut = df_mut["ts"] >= pd.Timestamp("2022-09-03 00:00")
    for col in (
        "amount", "amount_paid", "amount_received",
        "src_out_burst", "src_out_velocity_ratio",
    ):
        df_mut.loc[fut, col] = 99999.0

    f1, cols, _ = peer_features.build_train_peer_features(df, bucket="1D", min_peer_size=3)
    f2, _, _ = peer_features.build_train_peer_features(df_mut, bucket="1D", min_peer_size=3)
    early1 = f1[f1["ts"] < pd.Timestamp("2022-09-03 00:00")][cols].to_numpy()
    early2 = f2[f2["ts"] < pd.Timestamp("2022-09-03 00:00")][cols].to_numpy()
    assert np.array_equal(early1, early2)


def test_same_timestamp_permutation_and_general_row_order_invariance():
    rows = [
        _make_row("2022-09-01 09:00", f"P{i}", f"R{i}", 100.0 + i, src_burst=1.0 + i % 3)
        for i in range(6)
    ]
    rows += [
        _make_row("2022-09-02 12:00", f"Q{i}", f"T{i}", 50.0 * (i + 1), src_burst=float(i + 1))
        for i in range(4)
    ]
    df = pd.DataFrame(rows)
    df["row_id"] = range(len(df))
    f_orig, cols, _ = peer_features.build_train_peer_features(df, bucket="1D", min_peer_size=3)
    f_rev, _, _ = peer_features.build_train_peer_features(
        df.iloc[::-1].reset_index(drop=True), bucket="1D", min_peer_size=3
    )
    a = f_orig.sort_values("row_id")[cols].to_numpy()
    b = f_rev.sort_values("row_id")[cols].to_numpy()
    assert np.array_equal(a, b)


def test_same_timestamp_batch_does_not_self_influence_with_bucket_none():
    rows = [
        _make_row("2022-09-01 00:00", f"S{i}", f"D{i}", 100.0, src_burst=1.0)
        for i in range(5)
    ]
    rows += [
        _make_row("2022-09-01 00:01", "TARGET1", "R1", 100.0, src_burst=1.0),
        _make_row("2022-09-01 00:01", "TARGET2", "R2", 999999.0, src_burst=99.0),
    ]
    df = pd.DataFrame(rows)
    out, _ = peer_features.build_train_peer_features(df, bucket=None, min_peer_size=3)[:2]
    t1 = out[out["from_account"] == "TARGET1"].iloc[0]
    # TARGET1 must not see TARGET2's simultaneous extreme burst/amount at 00:01.
    assert t1["src_burst_3d_peer_z"] == pytest.approx(0.0)
    assert t1["src_amt_currency_peer_z"] == pytest.approx(0.0)


def test_label_flip_invariance():
    df = _build_full_pipeline_frame(seed=11)
    tr, _, _ = model.time_split(df)
    tr_flipped = tr.copy()
    tr_flipped["is_laundering"] = 1 - tr_flipped["is_laundering"]

    f1, cols, b1 = peer_features.build_train_peer_features(tr, bucket="1D", min_peer_size=5)
    f2, _, b2 = peer_features.build_train_peer_features(tr_flipped, bucket="1D", min_peer_size=5)
    assert np.array_equal(f1[cols].to_numpy(), f2[cols].to_numpy())
    assert b1.cohort_stats == b2.cohort_stats


def test_validation_and_test_isolation():
    df = _build_full_pipeline_frame(seed=5)
    tr, va, te = model.time_split(df)
    tr_p, cols, base = peer_features.build_train_peer_features(tr, bucket="1D", min_peer_size=5)
    stats_before = dict(base.cohort_stats)
    va_p, _ = peer_features.transform_peer_features(va, base)
    te_p, _ = peer_features.transform_peer_features(te, base)

    # Transform wildly mutated test data and confirm the frozen baseline stays immutable.
    te_mut = te.copy()
    te_mut["amount"] = te_mut["amount"] * 1000.0
    te_mut["amount_paid"] = te_mut["amount_paid"] * 1000.0
    te_mut["amount_received"] = te_mut["amount_received"] * 1000.0
    te_mut_p, _ = peer_features.transform_peer_features(te_mut, base)

    assert base.cohort_stats == stats_before
    va_p2, _ = peer_features.transform_peer_features(va, base)
    assert np.array_equal(va_p[cols].to_numpy(), va_p2[cols].to_numpy())
    assert not np.array_equal(te_p["src_amt_currency_peer_z"].to_numpy(),
                              te_mut_p["src_amt_currency_peer_z"].to_numpy())
    assert not tr_p[cols].isna().any().any()
    assert not te_mut_p[cols].isna().any().any()
    assert np.isfinite(te_mut_p[cols].to_numpy()).all()


def test_self_influence_prevention_exact_loao():
    # 4 peers at 100.0 + 1 outlier account "ME" at 10000.0.
    # With LOAO and min_peer_size=4, "ME" sees ONLY the 4 peers (median=100, scale=0.25).
    rows = [_make_row("2022-09-01 00:00", f"P{i}", f"D{i}", 100.0) for i in range(4)]
    rows.append(_make_row("2022-09-01 00:00", "ME", "D_ME", 10000.0))
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)

    probe = pd.DataFrame([_make_row("2022-09-02 00:00", "ME", "D_NEW", 100.0)])
    out, _ = peer_features.transform_peer_features(probe, base)
    # Without LOAO, median/MAD could shift toward ME; with exact LOAO, 100.0 gives exact 0.0z.
    assert out.loc[0, "src_amt_currency_peer_z"] == pytest.approx(0.0)

    # If cohort has exactly 4 accounts (incl. "ME"), excluding "ME" leaves 3 < 4 -> neutral 0.0.
    small_rows = [_make_row("2022-09-01 00:00", f"P{i}", f"D{i}", 100.0) for i in range(3)]
    small_rows.append(_make_row("2022-09-01 00:00", "ME", "D_ME", 10000.0))
    small_base = peer_features.fit_peer_baseline(pd.DataFrame(small_rows), min_peer_size=4)
    out_small, _ = peer_features.transform_peer_features(probe, small_base)
    assert out_small.loc[0, "src_amt_currency_peer_z"] == 0.0


def test_equal_account_weighting_prevents_whale_dominance():
    # 4 ordinary accounts (1 tx each at 100.0) vs 1 whale (200 txns at 100000.0).
    rows = [_make_row("2022-09-01 00:00", f"ORD{i}", f"D{i}", 100.0) for i in range(4)]
    for j in range(200):
        rows.append(_make_row("2022-09-01 01:00", "WHALE", f"DW{j}", 100000.0))
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    stat = base.cohort_stats[("src", "low", "us dollar", "log_amt")]
    assert stat.count == 5  # 5 accounts, NOT 204 transactions!
    assert stat.median == pytest.approx(np.log1p(100.0), rel=1e-5)


def test_zero_mad_uses_floor_and_clips_to_bounds():
    rows = [_make_row("2022-09-01 00:00", f"P{i}", f"D{i}", 50.0, src_burst=2.0) for i in range(5)]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "EXTREME", "R", 1e9, src_burst=500.0),
    ])
    out, _ = peer_features.transform_peer_features(probe, base)
    assert out.loc[0, "src_burst_3d_peer_z"] == pytest.approx(10.0)
    assert out.loc[0, "src_amt_currency_peer_z"] == pytest.approx(10.0)
    assert out.loc[0, "src_burst_3d_peer_z"].dtype == np.float32


def test_sparse_cohort_fallback_and_currency_isolation():
    # Only 2 "high" tier accounts (< min_peer_size=4), plus 4 "low" tier -> falls back to ALL.
    rows = [
        _make_row(
            "2022-09-01 00:00", f"LO{i}", f"D{i}", 100.0, "US Dollar",
            src_cnt=2.0, src_burst=1.0,
        )
        for i in range(4)
    ]
    rows += [
        _make_row(
            "2022-09-01 00:00", f"HI{i}", f"H{i}", 100.0, "US Dollar",
            src_cnt=50.0, src_burst=1.0,
        )
        for i in range(2)
    ]
    # Only 1 Yen row: must NEVER fall back to US Dollar!
    rows.append(_make_row("2022-09-01 00:00", "JP", "JD", 15000.0, "Yen", src_cnt=2.0))
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)

    probe_usd = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "NEW_HI", "X", 100.0, "US Dollar",
            src_cnt=60.0, src_burst=5.0,
        )
    ])
    probe_yen = pd.DataFrame([
        _make_row("2022-09-02 00:00", "NEW_JP", "Y", 15000.0, "Yen", src_cnt=2.0)
    ])
    out_usd, _ = peer_features.transform_peer_features(probe_usd, base)
    out_yen, _ = peer_features.transform_peer_features(probe_yen, base)
    # burst_3d falls back to ALL (median=1, floor=1.0) -> (5 - 1) / 1.0 = +4.0
    assert out_usd.loc[0, "src_burst_3d_peer_z"] == pytest.approx(4.0)
    # Yen stays 0.0 (no cross-currency fallback to USD).
    assert out_yen.loc[0, "src_amt_currency_peer_z"] == 0.0


def test_double_entry_currency_and_case_insensitivity():
    # Train receivers get 140 Yen (credited via receiving_currency).
    rows = [
        _make_row(
            "2022-09-01 00:00", f"S{i}", f"R{i}",
            amt_paid=1.0, pay_cur="US Dollar", amt_rec=140.0, rec_cur=" yen ",
        )
        for i in range(5)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    probe = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "SX", "RX",
            amt_paid=1.0, pay_cur="us dollar", amt_rec=140.0, rec_cur="YEN",
        )
    ])
    out, _ = peer_features.transform_peer_features(probe, base)
    assert out.loc[0, "src_amt_currency_peer_z"] == pytest.approx(0.0)
    assert out.loc[0, "dst_amt_currency_peer_z"] == pytest.approx(0.0)


def test_source_destination_separation():
    # Senders have burst=1, receivers have burst=10. Roles must stay strictly separated.
    rows = [
        _make_row("2022-09-01 00:00", f"S{i}", f"R{i}", 100.0, src_burst=1.0, dst_burst=10.0)
        for i in range(5)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "SX", "RX", 100.0, src_burst=10.0, dst_burst=10.0)
    ])
    out, _ = peer_features.transform_peer_features(probe, base)
    assert out.loc[0, "src_burst_3d_peer_z"] == pytest.approx(9.0)
    assert out.loc[0, "dst_burst_3d_peer_z"] == pytest.approx(0.0)


def test_new_account_neutrality_and_gap_sentinel_excluded():
    rows = [
        _make_row("2022-09-01 00:00", f"A{i}", f"B{i}", 100.0, src_cnt=2.0, src_gap=2.0)
        for i in range(5)
    ]
    # Add many new accounts with gap=-1.0 sentinel: must NOT affect active gap peer median.
    rows += [
        _make_row("2022-09-01 00:00", f"N{i}", f"M{i}", 100.0, src_cnt=0.0, src_gap=-1.0)
        for i in range(10)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    assert base.cohort_stats[("src", "ALL", "gap")].median == pytest.approx(2.0)

    probe_new = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "BRAND_NEW", "R", 100.0,
            src_cnt=0.0, dst_cnt=0.0, src_gap=-1.0,
        )
    ])
    out, _ = peer_features.transform_peer_features(probe_new, base)
    for col in (
        "src_burst_3d_peer_z", "dst_burst_3d_peer_z", "src_velocity_peer_z",
        "dst_velocity_peer_z", "src_unique_cp_3d_peer_z", "dst_unique_cp_3d_peer_z",
        "src_gap_peer_z",
    ):
        assert out.loc[0, col] == 0.0


def test_dormant_accounts_and_high_volume_hubs_vs_peers():
    # Quiet (low) accounts normally sleep ~log1p(240h) ~ 5.48; whale accounts act daily ~log1p(1h).
    rows = [
        _make_row(
            "2022-09-01 00:00", f"Q{i}", f"QD{i}", 100.0,
            src_cnt=2.0, src_gap=5.5, src_burst=1.0,
        )
        for i in range(5)
    ]
    rows += [
        _make_row(
            "2022-09-01 00:00", f"W{i}", f"WD{i}", 500.0,
            src_cnt=150.0, src_gap=0.7, src_burst=12.0,
        )
        for i in range(5)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)

    probes = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "DORM_LEGIT", "X", 100.0,
            src_cnt=2.0, src_gap=5.5, src_vel=1.0,
        ),
        _make_row(
            "2022-09-02 00:00", "DORM_MULE", "Y", 100.0,
            src_cnt=2.0, src_gap=5.5, src_vel=8.0,
        ),
        _make_row(
            "2022-09-02 00:00", "STEADY_HUB", "Z", 500.0,
            src_cnt=150.0, src_gap=0.7, src_burst=12.0,
        ),
    ])
    out, _ = peer_features.transform_peer_features(probes, base)
    out = out.set_index("from_account")
    assert out.loc["DORM_LEGIT", "src_gap_peer_z"] == pytest.approx(0.0)
    assert out.loc["DORM_MULE", "src_velocity_peer_z"] > 5.0
    assert out.loc["STEADY_HUB", "src_burst_3d_peer_z"] == pytest.approx(0.0)


def test_missing_bank_ignored_and_non_finite_inputs_rejected():
    df = pd.DataFrame([_make_row("2022-09-01 00:00", f"S{i}", f"D{i}", 50.0) for i in range(5)])
    # Bank columns intentionally absent: must work cleanly.
    out, cols, base = peer_features.build_train_peer_features(df, bucket="1D", min_peer_size=2)
    assert not out[cols].isna().any().any()

    bad = df.copy()
    bad.loc[0, "src_out_burst"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        peer_features.fit_peer_baseline(bad, min_peer_size=2)

    bad_cur = df.copy()
    bad_cur.loc[0, "payment_currency"] = None
    with pytest.raises(ValueError, match="payment_currency"):
        peer_features.transform_peer_features(bad_cur, base)


def test_outputs_bounded_finite_float32_and_account_summary():
    df = _build_full_pipeline_frame(seed=7)
    tr, va, te = model.time_split(df)
    tr_p, cols, base = peer_features.build_train_peer_features(tr, bucket="1D", min_peer_size=10)
    te_p, _ = peer_features.transform_peer_features(te, base)

    for frame in (tr_p, te_p):
        for c in cols:
            assert frame[c].dtype == np.float32
        arr = frame[cols].to_numpy()
        assert np.isfinite(arr).all()
        assert arr.min() >= -10.0 and arr.max() <= 10.0

    summary = peer_features.account_peer_summary(te_p, base)
    assert not summary.empty
    assert ((summary["peer_outlier_score"] >= 0.0) & (summary["peer_outlier_score"] < 1.0)).all()
    assert summary["peer_reason"].str.contains("tier").all()


def test_loao_sorted_order_stats_match_reference_delete_median():
    rng = np.random.default_rng(123)
    cases = [
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 10.0]),
        np.array([1.0, 2.0, 2.0, 2.0, 9.0, 100.0]),
        np.sort(rng.normal(0.0, 3.0, size=31)),
        np.sort(rng.integers(0, 5, size=32).astype(float)),
    ]
    for arr in cases:
        arr_ro = arr.copy()
        arr_ro.setflags(write=False)
        full_ref_med = float(np.median(arr_ro))
        full_ref_mad = float(np.median(np.abs(arr_ro - full_ref_med)))
        full_fast = peer_features._compute_peer_stat_sorted(arr_ro, 0.25)
        assert full_fast.median == pytest.approx(full_ref_med, abs=1e-12)
        assert full_fast.scale == pytest.approx(max(1.4826 * full_ref_mad, 0.25), abs=1e-12)

        for pos in range(len(arr_ro)):
            trimmed = np.delete(arr_ro, pos)
            ref_med = float(np.median(trimmed))
            ref_mad = float(np.median(np.abs(trimmed - ref_med)))
            ref_scale = max(1.4826 * ref_mad, 0.25)
            fast = peer_features._loao_peer_stat(arr_ro, pos, 0.25)
            assert fast.count == len(trimmed)
            assert fast.median == pytest.approx(ref_med, abs=1e-12)
            assert fast.scale == pytest.approx(ref_scale, abs=1e-12)


def test_loao_adversarial_primary_and_fallback_exclusion():
    # Primary "low" tier has bursts [1, 2, 3, 50] with TARGET=50 (4 accounts, min_peer_size=3):
    # - WITH TARGET: median=2.5, MAD=1.0, scale=1.4826
    # - LOAO (excl TARGET): [1, 2, 3] -> median=2.0, MAD=1.0, scale=max(1.4826*1, 1.0)=1.4826
    rows = [
        _make_row("2022-09-01 00:00", "L1", "D1", 10.0, src_cnt=2.0, src_burst=1.0),
        _make_row("2022-09-01 00:00", "L2", "D2", 10.0, src_cnt=2.0, src_burst=2.0),
        _make_row("2022-09-01 00:00", "L3", "D3", 10.0, src_cnt=2.0, src_burst=3.0),
        _make_row("2022-09-01 00:00", "TARGET", "DT", 10.0, src_cnt=2.0, src_burst=50.0),
    ]
    # Add 2 "high" tier accounts so "high" alone has < 3 peers, triggering ALL fallback.
    # TARGET is ABSENT from "high" tier but PRESENT in "ALL"!
    rows += [
        _make_row("2022-09-01 00:00", "H1", "DH1", 10.0, src_cnt=40.0, src_burst=4.0),
        _make_row("2022-09-01 00:00", "H2", "DH2", 10.0, src_cnt=40.0, src_burst=6.0),
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=3)

    # 1. Primary tier self-exclusion (TARGET in "low": peers = [1, 2, 3], med=2.0, scale=1.4826)
    probe_primary = pd.DataFrame([
        _make_row("2022-09-02 00:00", "TARGET", "D", 10.0, src_cnt=2.0, src_burst=5.0)
    ])
    out_p, _ = peer_features.transform_peer_features(probe_primary, base)
    assert out_p.loc[0, "src_burst_3d_peer_z"] == pytest.approx(
        (5.0 - 2.0) / 1.4826, rel=1e-5
    )

    # 2. TARGET absent from "high", present in fallback "ALL":
    #    ALL w/o TARGET = [1, 2, 3, 4, 6] -> med=3.0, MAD=1.0 -> scale=1.4826
    probe_fb = pd.DataFrame([
        _make_row("2022-09-02 00:00", "TARGET", "D", 10.0, src_cnt=40.0, src_burst=6.0)
    ])
    out_fb, _ = peer_features.transform_peer_features(probe_fb, base)
    assert out_fb.loc[0, "src_burst_3d_peer_z"] == pytest.approx(
        (6.0 - 3.0) / 1.4826, rel=1e-5
    )

    # 3. Minimum peer size checked AFTER exclusion:
    #    With min_peer_size=4, "low" has 4 accounts so removing TARGET leaves 3 < 4 -> falls back!
    #    ALL without TARGET has 5 >= 4 -> uses ALL (med=3.0, scale=1.4826).
    base4 = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    out_p4, _ = peer_features.transform_peer_features(probe_primary, base4)
    assert out_p4.loc[0, "src_burst_3d_peer_z"] == pytest.approx(
        (5.0 - 3.0) / 1.4826, rel=1e-5
    )


def test_validation_and_test_transformed_mutation_isolation():
    df = _build_full_pipeline_frame(seed=13)
    tr, va, te = model.time_split(df)
    tr_p, cols, base = peer_features.build_train_peer_features(tr, bucket="1D", min_peer_size=5)
    va_orig, _ = peer_features.transform_peer_features(va, base)

    # Actually transform wildly mutated validation and test frames.
    te_mut = te.copy()
    te_mut["src_out_burst"] = te_mut["src_out_burst"] + 500.0
    te_mut["amount"] = te_mut["amount"] * 1000.0
    te_mut["amount_paid"] = te_mut["amount_paid"] * 1000.0
    te_mut["amount_received"] = te_mut["amount_received"] * 1000.0
    te_mut_p, _ = peer_features.transform_peer_features(te_mut, base)

    # Re-transforming original va must stay bit-identical (frozen baseline unaffected).
    va_after, _ = peer_features.transform_peer_features(va, base)
    assert np.array_equal(va_orig[cols].to_numpy(), va_after[cols].to_numpy())
    # Baseline statistics themselves did not mutate.
    assert np.all(te_mut_p["src_burst_3d_peer_z"].to_numpy() >= -10.0)
    assert np.all(te_mut_p["src_burst_3d_peer_z"].to_numpy() <= 10.0)
    assert not tr_p[cols].isna().any().any()


def test_multiple_genuine_whale_tier_accounts():
    # 35 distinct whale accounts (src_out_cnt_prior >= 100) with steady burst=15.
    rows = [
        _make_row("2022-09-01 00:00", f"WHALE_{i}", f"CP_{i}", 500.0, src_cnt=120.0, src_burst=15.0)
        for i in range(35)
    ]
    rows += [
        _make_row("2022-09-01 00:00", f"LOW_{i}", f"LCP_{i}", 50.0, src_cnt=2.0, src_burst=1.0)
        for i in range(35)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=30)
    wstat = base.cohort_stats[("src", "whale", "burst_3d")]
    assert wstat.count == 35
    assert wstat.median == pytest.approx(15.0)

    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "WHALE_0", "X", 500.0, src_cnt=125.0, src_burst=15.0),
        _make_row("2022-09-02 00:00", "LOW_0", "Y", 50.0, src_cnt=3.0, src_burst=15.0),
    ])
    out, _ = peer_features.transform_peer_features(probe, base)
    out = out.set_index("from_account")
    assert out.loc["WHALE_0", "src_burst_3d_peer_z"] == pytest.approx(0.0)
    assert out.loc["LOW_0", "src_burst_3d_peer_z"] == pytest.approx(10.0)


def test_invalid_negative_and_fractional_prior_counts_raise():
    df_neg = pd.DataFrame([_make_row("2022-09-01 00:00", "A", "B", 10.0, src_cnt=-1.0)])
    with pytest.raises(ValueError, match="non-negative integers"):
        peer_features.fit_peer_baseline(df_neg, min_peer_size=1)

    df_frac = pd.DataFrame([_make_row("2022-09-01 00:00", "A", "B", 10.0, dst_cnt=2.5)])
    with pytest.raises(ValueError, match="non-negative integers"):
        peer_features.fit_peer_baseline(df_frac, min_peer_size=1)


def test_account_peer_summary_uses_dominant_dst_cohort_and_min_size():
    # 5 receivers in "low" tier with dst_burst=1, plus 2 senders in "low" (< min_peer_size=4).
    rows = [
        _make_row(
            "2022-09-01 00:00", f"S{i}", f"RCV{i}", 100.0,
            src_cnt=2.0, dst_cnt=2.0, src_burst=1.0, dst_burst=1.0,
        )
        for i in range(5)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    # Probe receives a massive burst (dst_burst=8) -> dominant role is "dst", cohort_n=5.
    probe = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "OTHER", "RCV_ONLY", 100.0,
            src_cnt=2.0, dst_cnt=2.0, src_burst=1.0, dst_burst=8.0,
        )
    ])
    scored, _ = peer_features.transform_peer_features(probe, base)
    summ = peer_features.account_peer_summary(scored, base).set_index("account")
    assert summ.loc["RCV_ONLY", "peer_cohort_n"] == 5
    assert "burst +" in summ.loc["RCV_ONLY", "peer_reason"]


def test_summary_tier_change_attributes_earlier_anomaly_tier():
    # "low" tier has 5 peers (burst=1); "medium" tier has 4 peers (burst=10).
    rows = [
        _make_row("2022-09-01 00:00", f"L{i}", f"LD{i}", 50.0, src_cnt=2.0, src_burst=1.0)
        for i in range(5)
    ]
    rows += [
        _make_row("2022-09-01 00:00", f"M{i}", f"MD{i}", 50.0, src_cnt=10.0, src_burst=10.0)
        for i in range(4)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    # ACCT spikes in "low" tier (burst=9 -> +8z), then later moves to "medium" (burst=10 -> 0z).
    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "ACCT", "D1", 50.0, src_cnt=2.0, src_burst=9.0),
        _make_row("2022-09-03 00:00", "ACCT", "D2", 50.0, src_cnt=10.0, src_burst=10.0),
    ])
    scored, _ = peer_features.transform_peer_features(probe, base)
    summ = peer_features.account_peer_summary(scored, base).set_index("account")
    assert summ.loc["ACCT", "peer_tier"] == "low"
    assert summ.loc["ACCT", "peer_cohort_n"] == 5
    reason = summ.loc["ACCT", "peer_reason"]
    assert reason.startswith("low tier (src burst, peers n=5):")
    assert "burst +8.0z" in reason


def test_summary_monetary_anomaly_and_cross_currency_attribution():
    # Src USD peers: 4 accounts at 100.0; Dst Yen peers: 6 accounts at 1000.0.
    rows = [
        _make_row(
            "2022-09-01 00:00", f"S{i}", f"R{i}",
            amt_paid=100.0, pay_cur="US Dollar", amt_rec=1000.0, rec_cur="Yen",
            src_cnt=2.0, dst_cnt=2.0,
        )
        for i in range(4)
    ]
    rows += [
        _make_row(
            "2022-09-01 00:00", f"S_EXTRA{i}", f"R_EXTRA{i}",
            amt_paid=50.0, pay_cur="Euro", amt_rec=1000.0, rec_cur="Yen",
            src_cnt=2.0, dst_cnt=2.0,
        )
        for i in range(2)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    # Cross-currency transfer: paid 100,000 USD (+10z vs 4 USD peers),
    # received 1,000,000 Yen (+10z vs 6 Yen peers); all non-monetary z-scores are 0.0.
    probe = pd.DataFrame([
        _make_row(
            "2022-09-02 00:00", "SRC_SPIKE", "DST_SPIKE",
            amt_paid=100_000.0, pay_cur="US Dollar", amt_rec=1_000_000.0, rec_cur="Yen",
            src_cnt=2.0, dst_cnt=2.0,
        )
    ])
    scored, _ = peer_features.transform_peer_features(probe, base)
    summ = peer_features.account_peer_summary(scored, base).set_index("account")

    # DST_SPIKE attributes to dst receiving-currency (yen) cohort n=6.
    assert summ.loc["DST_SPIKE", "peer_tier"] == "low"
    assert summ.loc["DST_SPIKE", "peer_cohort_n"] == 6
    assert "dst amount [yen], peers n=6" in summ.loc["DST_SPIKE", "peer_reason"]
    assert "amount +10.0z" in summ.loc["DST_SPIKE", "peer_reason"]
    # SRC_SPIKE attributes to src payment-currency (us dollar) cohort n=4, NOT Yen n=6.
    assert summ.loc["SRC_SPIKE", "peer_tier"] == "low"
    assert summ.loc["SRC_SPIKE", "peer_cohort_n"] == 4
    assert "src amount [us dollar], peers n=4" in summ.loc["SRC_SPIKE", "peer_reason"]
    assert "amount +10.0z" in summ.loc["SRC_SPIKE", "peer_reason"]


def test_summary_fallback_cohort_and_reason_consistency():
    # 4 low-tier USD senders + 2 high-tier USD senders (< min_peer_size=4 -> ALL fallback n=6).
    rows = [
        _make_row("2022-09-01 00:00", f"L{i}", f"LD{i}", 100.0, "US Dollar", src_cnt=2.0)
        for i in range(4)
    ]
    rows += [
        _make_row("2022-09-01 00:00", f"H{i}", f"HD{i}", 100.0, "US Dollar", src_cnt=50.0)
        for i in range(2)
    ]
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "NEW_HI", "X", 50000.0, "US Dollar", src_cnt=55.0)
    ])
    scored, _ = peer_features.transform_peer_features(probe, base)
    summ = peer_features.account_peer_summary(scored, base).set_index("account")
    assert summ.loc["NEW_HI", "peer_tier"] == "high"
    assert summ.loc["NEW_HI", "peer_cohort_n"] == 6
    reason = summ.loc["NEW_HI", "peer_reason"]
    assert "src amount [us dollar] fallback ALL, peers n=6" in reason
    assert "amount +10.0z" in reason


def test_summary_no_eligible_cohort_after_loao_reports_zero():
    # Exactly 4 accounts in baseline including TARGET; excluding TARGET leaves 3 < min_peer_size=4.
    rows = [
        _make_row("2022-09-01 00:00", f"P{i}", f"D{i}", 100.0, "US Dollar", src_cnt=2.0)
        for i in range(3)
    ]
    rows.append(_make_row("2022-09-01 00:00", "TARGET", "DT", 100.0, "US Dollar", src_cnt=2.0))
    base = peer_features.fit_peer_baseline(pd.DataFrame(rows), min_peer_size=4)
    probe = pd.DataFrame([
        _make_row("2022-09-02 00:00", "TARGET", "X", 99999.0, "US Dollar", src_cnt=2.0)
    ])
    scored, _ = peer_features.transform_peer_features(probe, base)
    summ = peer_features.account_peer_summary(scored, base).set_index("account")
    assert summ.loc["TARGET", "peer_cohort_n"] == 0
    assert "no eligible peer cohort; peers n=0" in summ.loc["TARGET", "peer_reason"]
