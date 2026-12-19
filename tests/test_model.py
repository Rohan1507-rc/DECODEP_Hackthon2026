"""Tests for the supervised layer: split integrity, scoring, and the queue.

Uses a small mock so training is fast. These check the pipeline is sound, not that any
particular score is achieved; the numbers that matter come from real data.
"""


import numpy as np
import pandas as pd
import pytest

from aml import aml_data, metrics, model, scoring
from aml.graph_features import prior_features


def _small():
    raw = aml_data.mock_aml_frames(n_accounts=1500, n_legit=8000, n_fan_in=15,
                                   n_fan_out=15, n_chains=15, n_cycles=10,
                                   n_scatter_gather=8, seed=1)
    return aml_data.load_aml_frame(raw)


def test_time_split_is_ordered_and_disjoint():
    df, cols = prior_features(_small())
    tr, va, te = model.time_split(df, 0.6, 0.2)
    assert len(tr) + len(va) + len(te) == len(df)
    # strictly increasing boundaries in time
    assert tr["ts"].max() <= va["ts"].min()
    assert va["ts"].max() <= te["ts"].min()


def test_scores_are_probabilities():
    df, cols = prior_features(_small())
    tr, _, te = model.time_split(df)
    clf = model.train_model(tr, cols)
    s = model.score(clf, te, cols)
    assert len(s) == len(te)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_model_beats_base_rate_on_mock():
    df, cols = prior_features(_small())
    tr, _, te = model.time_split(df)
    clf = model.train_model(tr, cols)
    s = model.score(clf, te, cols)
    ap = metrics.pr_auc(te["is_laundering"].to_numpy(), s)
    # the injected structure is separable, so the model should clear the base rate widely
    assert ap > 5 * te["is_laundering"].mean()


def test_account_queue_surfaces_laundering():
    df, cols = prior_features(_small())
    tr, _, te = model.time_split(df)
    clf = model.train_model(tr, cols)
    s = model.score(clf, te, cols)
    q = scoring.account_queue(te, s, top=10)
    assert len(q) == 10
    assert "reasons" in q.columns
    # the highest-priority accounts should be mostly laundering
    assert q["is_laundering_acct"].mean() >= 0.5


def test_at_budget_recovers_value():
    df, cols = prior_features(_small())
    tr, _, te = model.time_split(df)
    clf = model.train_model(tr, cols)
    s = model.score(clf, te, cols)
    b = metrics.at_budget(te, s, budget=int(0.03 * len(te)))
    # Multi-currency unconverted data must not silently combine value into one scalar.
    assert b["currency_basis"] == "multi_currency_unconverted"
    assert b["value_recall"] is None
    assert b["value_recall_by_currency"]
    assert all(0.0 <= v <= 1.0 for v in b["value_recall_by_currency"].values())
    assert b["recall"] > te["is_laundering"].mean()


def test_time_split_keeps_same_timestamp_groups_intact():
    base = pd.Timestamp("2022-09-01 00:00:00")
    ts = (
        [base] * 10
        + [base + pd.Timedelta(minutes=1)] * 5
        + [base + pd.Timedelta(minutes=2)] * 5
        + [base + pd.Timedelta(minutes=3)] * 5
    )
    df = pd.DataFrame({"ts": ts, "value": range(len(ts))})
    tr, va, te = model.time_split(df, train_frac=0.6, valid_frac=0.2)
    assert tr["ts"].max() < va["ts"].min()
    assert va["ts"].max() < te["ts"].min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_time_split_rejects_fewer_than_three_timestamps():
    base = pd.Timestamp("2022-09-01 00:00:00")
    df = pd.DataFrame({"ts": [base, base, base + pd.Timedelta(minutes=1)]})
    with pytest.raises(ValueError, match="at least 3 distinct timestamps"):
        model.time_split(df)


def test_training_is_reproducible_and_uses_explicit_no_random_early_stopping():
    df, cols = prior_features(_small())
    tr, va, te = model.time_split(df)
    clf1 = model.train_model(tr, cols)
    clf2 = model.train_model(tr, cols)
    assert clf1.early_stopping is False
    s1 = model.score(clf1, te, cols)
    s2 = model.score(clf2, te, cols)
    assert np.array_equal(s1, s2)


def test_platt_calibration_corrects_class_weighted_shift():
    # Controlled overlapping imbalanced scores where true base rate is 1% but
    # class-weighted raw scores are shifted by +ln(99) ~ +4.6 log-odds.
    rng = np.random.default_rng(42)
    n = 4000
    y = (rng.random(n) < 0.01).astype(int)
    true_logit = -5.2 + 2.5 * y + rng.normal(0.0, 0.8, n)
    raw_shifted = 1.0 / (1.0 + np.exp(-(true_logit + np.log(99.0))))

    cal = model.fit_platt_calibrator(raw_shifted[:2000], y[:2000])
    cal_test = model.calibrate_scores(cal, raw_shifted[2000:])
    y_test = y[2000:]

    raw_brier = metrics.brier_score(y_test, raw_shifted[2000:])
    cal_brier = metrics.brier_score(y_test, cal_test)
    assert cal_brier < raw_brier
    assert abs(cal_test.mean() - y_test.mean()) < 0.01
    assert metrics.pr_auc(y_test, cal_test) == pytest.approx(
        metrics.pr_auc(y_test, raw_shifted[2000:])
    )


def test_platt_calibration_uses_valid_df_and_preserves_ranking():
    df, cols = prior_features(_small())
    tr, va, te = model.time_split(df)
    clf = model.train_model(tr, cols)
    va_raw = model.score(clf, va, cols)
    te_raw = model.score(clf, te, cols)
    y_va = va["is_laundering"].to_numpy()
    y_te = te["is_laundering"].to_numpy()

    cal = model.fit_platt_calibrator(va_raw, y_va)
    va_cal = model.calibrate_scores(cal, va_raw)
    te_cal = model.calibrate_scores(cal, te_raw)

    assert 0.0 <= te_cal.min() and te_cal.max() <= 1.0
    # Calibration improves Brier on the validation set it was fitted on
    # and preserves ranking (PR-AUC) on the untouched test set.
    assert metrics.brier_score(y_va, va_cal) <= metrics.brier_score(y_va, va_raw)
    assert metrics.pr_auc(y_te, te_cal) == pytest.approx(metrics.pr_auc(y_te, te_raw))
