"""Supervised scoring over the leakage-safe streaming features.

A time split (train on the earliest transfers, test on the latest) so we never train
on the future, matching how this would run in production. The model is deliberately
feature-agnostic: it takes a `feature_cols` list, so the same code scores any feature
set. Laundering is rare, so we weight the positive class rather than resampling.

The point is not a single number. It is that combining the graph-derived signals in one
model beats every single hand threshold, and that the way to read it is per typology and
by value recovered under an investigation budget, not by accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

DEFAULTS = dict(
    max_leaf_nodes=31,
    learning_rate=0.1,
    max_iter=250,
    min_samples_leaf=50,
    l2_regularization=1.0,
    # Disable scikit-learn's default internal random holdout split (triggered for
    # n_samples > 10,000 when early_stopping="auto") to prevent non-temporal leakage.
    early_stopping=False,
    random_state=0,
)

_PROB_EPS = 1e-6


def time_split(df: pd.DataFrame, train_frac: float = 0.6, valid_frac: float = 0.2):
    """Split chronologically on whole timestamp groups into train / valid / test.

    Guarantees max(train.ts) < min(valid.ts) and max(valid.ts) < min(test.ts) so
    simultaneous transactions never straddle split boundaries. Raises ValueError
    if the dataset lacks enough distinct timestamps for three non-empty splits.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < valid_frac < 1.0 and train_frac + valid_frac < 1.0):
        raise ValueError("train_frac and valid_frac must be positive and sum to less than 1.0.")

    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    n = len(df)
    group_counts = df["ts"].value_counts().sort_index()
    if len(group_counts) < 3:
        raise ValueError(
            "Need at least 3 distinct timestamps for a strict chronological 3-way split."
        )

    cum = group_counts.cumsum().to_numpy()
    ts_index = group_counts.index
    # Choose the earliest whole-timestamp cutoffs reaching each target fraction while
    # keeping all three splits non-empty.
    train_end_idx = int(np.searchsorted(cum, n * train_frac, side="left"))
    train_end_idx = min(max(train_end_idx, 0), len(ts_index) - 3)
    valid_end_idx = int(np.searchsorted(cum, n * (train_frac + valid_frac), side="left"))
    valid_end_idx = min(max(valid_end_idx, train_end_idx + 1), len(ts_index) - 2)

    t_train_end = ts_index[train_end_idx]
    t_valid_end = ts_index[valid_end_idx]

    train = df[df["ts"] <= t_train_end].copy().reset_index(drop=True)
    valid = df[(df["ts"] > t_train_end) & (df["ts"] <= t_valid_end)].copy().reset_index(drop=True)
    test = df[df["ts"] > t_valid_end].copy().reset_index(drop=True)

    if train.empty or valid.empty or test.empty:
        raise ValueError("Unable to construct non-empty chronological timestamp-group splits.")
    return train, valid, test


def train_model(train_df: pd.DataFrame, feature_cols: list[str],
                label_col: str = "is_laundering", **params) -> HistGradientBoostingClassifier:
    """Fit a class-weighted gradient-boosted classifier on the given features.

    Because positive examples are weighted by neg/pos, raw outputs from `score()`
    are uncalibrated ranking scores rather than real-world probabilities. Use
    `fit_platt_calibrator()` on `valid_df` to obtain calibrated probabilities.
    """
    cfg = {**DEFAULTS, **params}
    x = train_df[feature_cols].to_numpy(np.float32)
    y = train_df[label_col].to_numpy(int)
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    w = np.where(y == 1, neg / pos, 1.0)
    model = HistGradientBoostingClassifier(**cfg)
    model.fit(x, y, sample_weight=w)
    return model


def score(model: HistGradientBoostingClassifier, df: pd.DataFrame,
          feature_cols: list[str]) -> np.ndarray:
    """Return uncalibrated positive-class ranking scores in [0, 1] for each row."""
    return model.predict_proba(df[feature_cols].to_numpy(np.float32))[:, 1]


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_calibrator(
    raw_scores: np.ndarray,
    y_true: np.ndarray,
) -> LogisticRegression:
    """Fit monotonic Platt calibration (logistic regression on score logits) on valid_df.

    Must be fitted strictly on held-out validation predictions, never on test_df.
    """
    y = np.asarray(y_true, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("Calibration requires both positive and negative examples in valid_df.")
    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(_logit(raw_scores).reshape(-1, 1), y)
    return calibrator


def calibrate_scores(calibrator: LogisticRegression, raw_scores: np.ndarray) -> np.ndarray:
    """Map uncalibrated ranking scores to validation-calibrated probability estimates."""
    return calibrator.predict_proba(_logit(raw_scores).reshape(-1, 1))[:, 1]
