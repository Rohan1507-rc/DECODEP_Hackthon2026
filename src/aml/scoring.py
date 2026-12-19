"""Account-level investigation prioritisation for reviewers.

An investigation priority score is a triage signal, NOT proof of criminal activity
and NOT a calibrated probability of guilt.

Transaction scores are aggregated per account without letting a single isolated
transfer dominate the entire ranking:

    risk = 0.55 * (sum of top-3 transfer scores / 3)
         + 0.30 * (elevated_tx_cnt / (tx_cnt + 2))
         + 0.15 * mean_tx_score

Queue priority combines `risk` with activity-shrunk burst concentration
(`max(peak_burst - 1, 0) / (activity + 3)`, so a 1-transaction account scores
0.0 instead of 1.0), distinct-counterparty support, structural flag presence,
and single-currency log value (mixed-currency accounts receive a neutral value
weight of 1.0 rather than summing incompatible currencies).

Limitations: weights are transparent heuristics chosen to prevent single-event
and single-transaction dominance; they have not been independently calibrated
on labelled real-world investigation outcomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .graph_features import structural_flags

_ELEVATED_SCORE_THRESHOLD = 0.5
_ELEVATED_PRIOR_WEIGHT = 2.0
_CONCENTRATION_PRIOR_WEIGHT = 3.0


def account_risk(
    df: pd.DataFrame,
    scores: np.ndarray,
    elevated_threshold: float = _ELEVATED_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Aggregate transfer scores per account with resilience against single-event spikes."""
    if len(df) != len(scores):
        raise ValueError("Length of df and scores must match.")
    if len(df) == 0:
        return pd.DataFrame(
            columns=["account", "risk", "max_tx_risk", "elevated_tx_cnt", "elevated_tx_share"]
        )

    score_arr = np.asarray(scores, dtype=float)
    events = pd.DataFrame({
        "account": np.concatenate([df["from_account"].to_numpy(), df["to_account"].to_numpy()]),
        "score": np.concatenate([score_arr, score_arr]),
    })
    events = events.sort_values(["account", "score"], ascending=[True, False], kind="mergesort")
    events["rank_desc"] = events.groupby("account", sort=False).cumcount()
    events["is_elevated"] = (events["score"] >= elevated_threshold).astype(int)

    agg = events.groupby("account", sort=True).agg(
        tx_cnt=("score", "size"),
        max_tx_risk=("score", "max"),
        mean_tx_risk=("score", "mean"),
        elevated_tx_cnt=("is_elevated", "sum"),
    )
    top3_sum = (
        events[events["rank_desc"] < 3]
        .groupby("account", sort=True)["score"]
        .sum()
        .reindex(agg.index, fill_value=0.0)
    )
    top3_padded_mean = top3_sum / 3.0
    elevated_shrunk = agg["elevated_tx_cnt"] / (agg["tx_cnt"] + _ELEVATED_PRIOR_WEIGHT)
    risk = np.clip(
        0.55 * top3_padded_mean + 0.30 * elevated_shrunk + 0.15 * agg["mean_tx_risk"],
        0.0,
        1.0,
    )

    return pd.DataFrame({
        "account": agg.index.to_numpy(),
        "risk": risk.to_numpy(),
        "max_tx_risk": agg["max_tx_risk"].to_numpy(),
        "elevated_tx_cnt": agg["elevated_tx_cnt"].to_numpy(dtype=int),
        "elevated_tx_share": (agg["elevated_tx_cnt"] / agg["tx_cnt"]).to_numpy(),
    })


def _reasons(row) -> str:
    out = []
    if row.fan_in_flag:
        out.append(f"fans in: {int(row.max_in_burst)} inflows in a short window")
    if row.fan_out_flag:
        out.append(f"fans out: {int(row.max_out_burst)} outflows in a short window")
    if row.passthrough_flag:
        out.append(f"u-turn: forwards funds it just received (match {row.rapid_passthrough:.2f})")
    if row.elevated_tx_cnt >= 2:
        out.append(f"{int(row.elevated_tx_cnt)} elevated-score transfers")
    if not out:
        out.append("elevated model score without a single clear structural pattern")
    return "; ".join(out)


def account_queue(
    df: pd.DataFrame,
    scores: np.ndarray,
    top: int = 50,
    elevated_threshold: float = _ELEVATED_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Ranked investigation queue with transparent sub-scores and structural reasons.

    `elevated_threshold` should match the score scale (e.g. calibrated probabilities
    on very-low-base-rate data may require a lower threshold than 0.5).
    """
    if not (0.0 <= elevated_threshold <= 1.0):
        raise ValueError("elevated_threshold must be between 0.0 and 1.0.")

    s = structural_flags(df)
    q = s.merge(
        account_risk(df, scores, elevated_threshold=elevated_threshold),
        on="account",
        how="left",
    )
    q["risk"] = q["risk"].fillna(0.0)
    q["max_tx_risk"] = q["max_tx_risk"].fillna(0.0)
    q["elevated_tx_cnt"] = q["elevated_tx_cnt"].fillna(0).astype(int)
    q["elevated_tx_share"] = q["elevated_tx_share"].fillna(0.0)

    q["value_moved"] = np.maximum(q["amt_in"], q["amt_out"])
    activity = q["in_cnt"] + q["out_cnt"]
    peak_burst = np.maximum(q["max_in_burst"], q["max_out_burst"])
    # Activity-shrunk concentration: a single transfer is never a burst (0.0).
    q["concentration"] = np.maximum(peak_burst - 1.0, 0.0) / (
        activity + _CONCENTRATION_PRIOR_WEIGHT
    )
    distinct_cp = q["distinct_in"] + q["distinct_out"]
    burst_boost = 0.5 + 0.5 * q["concentration"]
    counterparty_boost = 1.0 + 0.20 * np.log1p(distinct_cp)
    structure_boost = 1.0 + 0.25 * q["flagged"]
    # Keep mixed-currency accounts neutral relative to single-currency peers
    # (cohort median boost) rather than summing currencies or systematically penalising them.
    raw_value_boost = 1.0 + 0.10 * np.log1p(q["value_moved"].clip(lower=0.0))
    single_mask = (q["is_mixed_currency"] == 0) & q["value_moved"].notna()
    neutral_boost = float(raw_value_boost[single_mask].median()) if single_mask.any() else 1.0
    value_boost = raw_value_boost.where(single_mask, neutral_boost)
    q["priority"] = q["risk"] * burst_boost * counterparty_boost * structure_boost * value_boost

    q = (
        q.sort_values(
            ["priority", "risk", "account"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .head(top)
        .reset_index(drop=True)
    )
    q["reasons"] = [_reasons(r) for r in q.itertuples(index=False)]
    cols = [
        "account", "priority", "risk", "max_tx_risk", "elevated_tx_cnt",
        "elevated_tx_share", "primary_currency", "value_moved", "concentration",
        "max_in_burst", "max_out_burst", "is_laundering_acct", "reasons",
    ]
    return q[cols]
