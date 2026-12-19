"""Streaming behavioural intelligence features for money-mule detection.

Every historical feature strictly enforces `prior_ts < ts` (no same-timestamp
or future leakage) and is invariant to input row order. This module extends the
14 baseline features in `aml.graph_features` without modifying them.

Missing-history semantics:
- Velocity ratios (`*_velocity_ratio`): `0.0` when long-window prior count is 0.
- Balance shift (`dst_in_out_balance_shift`): `0.0` when no prior activity exists.
- Recency gap (`*_hours_since_prev_log`): `-1.0` for brand-new accounts with no
  strictly earlier activity, vs `>= 0.0` (`log1p(delta_hours)`) for active or
  dormant accounts so new accounts are never confused with dormant ones.
- Post-dormancy burst (`src_post_dormancy_burst_1d`): `0.0` unless an event
  strictly inside `[ts - short_window, ts)` followed a prior gap >= `dormancy_days`.
- Robust amount z-scores (`*_amt_log_mad_z`): scoped per `(account, leg_currency)`;
  returns `0.0` when fewer than 3 prior same-currency transfers exist in `long_window`.
  The trailing sample is capped at the 50 most recent transfers to bound CPU/RAM on
  high-volume accounts.
- Distinct-counterparty rolling bursts (`*_unique_*_3d`): `0` with no prior events.

Optional unsupervised `IsolationForest` experimentation is intentionally kept
separate from this module for Stage 6 ablation benchmarking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .aml_data import _format_bank_code, _require_non_empty_strings
from .graph_features import _currency_series, _flow_sides, _key_with_currency

BEHAVIOUR_FEATURE_COLS = [
    "src_out_burst_1d",
    "dst_in_burst_1d",
    "src_out_velocity_ratio",
    "dst_in_velocity_ratio",
    "dst_in_out_balance_shift",
    "src_hours_since_prev_log",
    "dst_hours_since_prev_log",
    "src_post_dormancy_burst_1d",
    "dst_amt_log_mad_z",
    "src_amt_log_mad_z",
    "dst_in_unique_senders_3d",
    "src_out_unique_rcvr_3d",
    "is_cross_currency",
    "is_cross_bank",
]

_MAD_SCALE_CONSISTENCY = 1.4826
_MAD_MIN_SCALE = 0.25
_MAD_Z_CLIP = 10.0
_MAD_MIN_HISTORY = 3
_MAD_MAX_TAIL = 50
_VELOCITY_SMOOTHING = 0.1
_NS_PER_HOUR = np.float64(3600 * 1_000_000_000)


def _ns_timestamps(series: pd.Series) -> np.ndarray:
    """Return timestamps as int64 nanoseconds for fast, exact window arithmetic."""
    return series.to_numpy("datetime64[ns]").astype(np.int64)


def _account_event_features(
    df: pd.DataFrame,
    short_ns: int,
    balance_ns: int,
    long_ns: int,
    dormancy_ns: int,
) -> dict[str, np.ndarray]:
    """Compute velocity, dormancy, reactivation, and balance-shift features in O(n log n)."""
    n = len(df)
    ts = _ns_timestamps(df["ts"])
    to_arr = df["to_account"].to_numpy()
    from_arr = df["from_account"].to_numpy()

    acct = np.concatenate([to_arr, from_arr])
    ts2 = np.concatenate([ts, ts])
    in_cnt = np.concatenate([np.ones(n, dtype=np.int32), np.zeros(n, dtype=np.int32)])
    out_cnt = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    is_in = np.concatenate([np.ones(n, dtype=bool), np.zeros(n, dtype=bool)])
    orig = np.concatenate([np.arange(n), np.arange(n)])

    order = np.lexsort((ts2, acct))
    acct_s, ts_s = acct[order], ts2[order]
    in_s, out_s = in_cnt[order], out_cnt[order]
    is_in_s, orig_s = is_in[order], orig[order]

    in_short = np.zeros(2 * n, dtype=np.float32)
    out_short = np.zeros(2 * n, dtype=np.float32)
    in_bal = np.zeros(2 * n, dtype=np.float32)
    out_bal = np.zeros(2 * n, dtype=np.float32)
    in_long = np.zeros(2 * n, dtype=np.float32)
    out_long = np.zeros(2 * n, dtype=np.float32)
    hrs_prev_log = np.full(2 * n, -1.0, dtype=np.float32)
    post_dorm_burst = np.zeros(2 * n, dtype=np.float32)

    bounds = np.flatnonzero(np.r_[True, acct_s[1:] != acct_s[:-1], True])
    for gi in range(len(bounds) - 1):
        a, b = bounds[gi], bounds[gi + 1]
        if b - a <= 1:
            continue
        gts = ts_s[a:b]
        m = b - a
        left_strict = gts.searchsorted(gts, side="left")
        left_short = gts.searchsorted(gts - short_ns, side="left")
        left_bal = gts.searchsorted(gts - balance_ns, side="left")
        left_long = gts.searchsorted(gts - long_ns, side="left")

        pin = np.empty(m + 1, dtype=np.int64)
        pin[0] = 0
        np.cumsum(in_s[a:b], dtype=np.int64, out=pin[1:])
        pout = np.empty(m + 1, dtype=np.int64)
        pout[0] = 0
        np.cumsum(out_s[a:b], dtype=np.int64, out=pout[1:])

        in_short[a:b] = pin[left_strict] - pin[left_short]
        out_short[a:b] = pout[left_strict] - pout[left_short]
        in_bal[a:b] = pin[left_strict] - pin[left_bal]
        out_bal[a:b] = pout[left_strict] - pout[left_bal]
        in_long[a:b] = pin[left_strict] - pin[left_long]
        out_long[a:b] = pout[left_strict] - pout[left_long]

        has_prior = left_strict > 0
        if has_prior.any():
            prev_ts = gts[np.maximum(left_strict - 1, 0)]
            gap_ns = np.where(has_prior, gts - prev_ts, 0)
            hrs = gap_ns / _NS_PER_HOUR
            hrs_prev_log[a:b] = np.where(has_prior, np.log1p(hrs), -1.0)
            # Mark events following a dormancy gap using strictly prior timestamps only.
            is_react = (has_prior & (gap_ns >= dormancy_ns)).astype(np.int64)
            preact = np.empty(m + 1, dtype=np.int64)
            preact[0] = 0
            np.cumsum(is_react, out=preact[1:])
            react_in_short = (preact[left_strict] - preact[left_short]) > 0
            all_in_short = in_short[a:b] + out_short[a:b]
            post_dorm_burst[a:b] = np.where(react_in_short, all_in_short, 0.0)

    def gather(arr: np.ndarray, want_in: bool) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        mask = is_in_s if want_in else ~is_in_s
        out[orig_s[mask]] = arr[mask]
        return out

    short_days = short_ns / (86400 * 1_000_000_000)
    long_days = long_ns / (86400 * 1_000_000_000)

    src_out_1d = gather(out_short, False)
    src_out_14d = gather(out_long, False)
    dst_in_1d = gather(in_short, True)
    dst_in_14d = gather(in_long, True)

    src_vel = np.where(
        src_out_14d > 0,
        (src_out_1d / short_days + _VELOCITY_SMOOTHING)
        / (src_out_14d / long_days + _VELOCITY_SMOOTHING),
        0.0,
    ).astype(np.float32)
    dst_vel = np.where(
        dst_in_14d > 0,
        (dst_in_1d / short_days + _VELOCITY_SMOOTHING)
        / (dst_in_14d / long_days + _VELOCITY_SMOOTHING),
        0.0,
    ).astype(np.float32)

    d_in_b = gather(in_bal, True)
    d_out_b = gather(out_bal, True)
    d_in_l = gather(in_long, True)
    d_out_l = gather(out_long, True)
    bal_b = (d_in_b - d_out_b) / (d_in_b + d_out_b + 1.0)
    bal_l = (d_in_l - d_out_l) / (d_in_l + d_out_l + 1.0)
    bal_shift = np.where((d_in_l + d_out_l) > 0, np.abs(bal_b - bal_l), 0.0).astype(np.float32)

    return {
        "src_out_burst_1d": src_out_1d,
        "dst_in_burst_1d": dst_in_1d,
        "src_out_velocity_ratio": src_vel,
        "dst_in_velocity_ratio": dst_vel,
        "dst_in_out_balance_shift": bal_shift,
        "src_hours_since_prev_log": gather(hrs_prev_log, False),
        "dst_hours_since_prev_log": gather(hrs_prev_log, True),
        "src_post_dormancy_burst_1d": gather(post_dorm_burst, False),
    }


def _rolling_mad_zscore(
    key: pd.Series,
    ts_ns: np.ndarray,
    amounts: np.ndarray,
    window_ns: int,
    max_tail: int = _MAD_MAX_TAIL,
    min_history: int = _MAD_MIN_HISTORY,
) -> np.ndarray:
    """Strictly-prior robust median/MAD z-score on log1p(amount) per key.

    Sorting tied timestamps by log-amount keeps the capped trailing window
    deterministic and row-order invariant even under dense timestamp ties.
    """
    n = len(key)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out

    log_amt = np.log1p(np.maximum(amounts, 0.0))
    k = key.to_numpy()
    order = np.lexsort((log_amt, ts_ns, k))
    k_s, ts_s, x_s = k[order], ts_ns[order], log_amt[order]

    z_s = np.zeros(n, dtype=np.float32)
    bounds = np.flatnonzero(np.r_[True, k_s[1:] != k_s[:-1], True])
    for gi in range(len(bounds) - 1):
        a, b = bounds[gi], bounds[gi + 1]
        if b - a <= min_history:
            continue
        gts = ts_s[a:b]
        gx = x_s[a:b]
        left_strict = np.searchsorted(gts, gts, side="left")
        left_win = np.searchsorted(gts, gts - window_ns, side="left")
        for i in range(b - a):
            hi = int(left_strict[i])
            lo = max(int(left_win[i]), hi - max_tail)
            if hi - lo < min_history:
                continue
            sample = gx[lo:hi]
            med = float(np.median(sample))
            mad = float(np.median(np.abs(sample - med)))
            scale = max(_MAD_SCALE_CONSISTENCY * mad, _MAD_MIN_SCALE)
            z = (gx[i] - med) / scale
            z_s[a + i] = float(np.clip(z, -_MAD_Z_CLIP, _MAD_Z_CLIP))

    out[order] = z_s
    return out


def _rolling_unique_counterparties(
    acct: pd.Series,
    cp: pd.Series,
    ts_ns: np.ndarray,
    window_ns: int,
) -> np.ndarray:
    """Exact count of distinct counterparties active in [ts - window, ts) per account.

    Merges overlapping active intervals `(t, t + window]` per `(acct, cp)` pair in
    one vectorized pass so repeated transfers never double-count and same-timestamp
    events are strictly excluded (`start < ts` and `end < ts`).
    """
    n = len(acct)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out

    pairs = (
        pd.DataFrame({"a": acct.to_numpy(), "c": cp.to_numpy(), "t": ts_ns})
        .drop_duplicates()
        .sort_values(["a", "c", "t"], kind="mergesort")
        .reset_index(drop=True)
    )
    pa = pairs["a"].to_numpy()
    pc = pairs["c"].to_numpy()
    pt = pairs["t"].to_numpy(dtype=np.int64)

    same_prev = np.r_[False, (pa[1:] == pa[:-1]) & (pc[1:] == pc[:-1])]
    same_next = np.r_[(pa[:-1] == pa[1:]) & (pc[:-1] == pc[1:]), False]

    gap_prev = np.where(same_prev, pt - np.r_[pt[0], pt[:-1]], window_ns + 1)
    gap_next = np.where(same_next, np.r_[pt[1:], pt[-1]] - pt, window_ns + 1)

    is_start = (~same_prev) | (gap_prev > window_ns)
    is_end = (~same_next) | (gap_next > window_ns)

    ev_acct = np.concatenate([pa[is_start], pa[is_end]])
    ev_ts = np.concatenate([pt[is_start], pt[is_end] + window_ns])
    ev_delta = np.concatenate([
        np.ones(int(is_start.sum()), dtype=np.int64),
        -np.ones(int(is_end.sum()), dtype=np.int64),
    ])

    ev_order = np.lexsort((ev_ts, ev_acct))
    ea_s, et_s, ed_s = ev_acct[ev_order], ev_ts[ev_order], ev_delta[ev_order]
    ev_bounds = np.flatnonzero(np.r_[True, ea_s[1:] != ea_s[:-1], True])
    events_by_acct = {}
    for gi in range(len(ev_bounds) - 1):
        x, y = ev_bounds[gi], ev_bounds[gi + 1]
        m = y - x
        ep = np.empty(m + 1, dtype=np.int64)
        ep[0] = 0
        np.cumsum(ed_s[x:y], out=ep[1:])
        events_by_acct[ea_s[x]] = (et_s[x:y], ep)

    q_acct = acct.to_numpy()
    q_order = np.lexsort((ts_ns, q_acct))
    qa_s, qt_s = q_acct[q_order], ts_ns[q_order]
    q_bounds = np.flatnonzero(np.r_[True, qa_s[1:] != qa_s[:-1], True])
    for gi in range(len(q_bounds) - 1):
        x, y = q_bounds[gi], q_bounds[gi + 1]
        ev = events_by_acct.get(qa_s[x])
        if ev is None:
            continue
        et_a, ep_a = ev
        idx = et_a.searchsorted(qt_s[x:y], side="left")
        out[q_order[x:y]] = ep_a[idx]
    return out


def behavioural_features(
    df: pd.DataFrame,
    short_window: str = "1D",
    balance_window: str = "3D",
    long_window: str = "14D",
    dormancy_days: float = 7.0,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (df_with_behaviour_features, BEHAVIOUR_FEATURE_COLS).

    Preserves row-order invariance and strict `prior_ts < ts` semantics.
    Output rows are sorted stably by `ts` (matching `aml.graph_features.prior_features`).
    """
    short_ns = int(pd.Timedelta(short_window).value)
    balance_ns = int(pd.Timedelta(balance_window).value)
    long_ns = int(pd.Timedelta(long_window).value)
    dormancy_ns = int(dormancy_days * 86400 * 1_000_000_000)
    if not (0 < short_ns <= balance_ns <= long_ns):
        raise ValueError("Windows must satisfy 0 < short_window <= balance_window <= long_window.")
    if dormancy_days <= 0:
        raise ValueError("dormancy_days must be positive.")

    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    ts_ns = _ns_timestamps(df["ts"])
    src, dst = df["from_account"], df["to_account"]
    out_cur, in_cur, out_amt, in_amt = _flow_sides(df)

    ev_feats = _account_event_features(df, short_ns, balance_ns, long_ns, dormancy_ns)
    dst_mad_z = _rolling_mad_zscore(_key_with_currency(dst, in_cur), ts_ns, in_amt, long_ns)
    src_mad_z = _rolling_mad_zscore(_key_with_currency(src, out_cur), ts_ns, out_amt, long_ns)
    dst_uniq_3d = _rolling_unique_counterparties(dst, src, ts_ns, balance_ns)
    src_uniq_3d = _rolling_unique_counterparties(src, dst, ts_ns, balance_ns)

    if "payment_currency" in df.columns and "receiving_currency" in df.columns:
        pay_cur = _currency_series(df, "payment_currency")
        rec_cur = _currency_series(df, "receiving_currency")
        is_cross_cur = (
            pay_cur.str.casefold() != rec_cur.str.casefold()
        ).astype(np.float32).to_numpy()
    else:
        is_cross_cur = np.zeros(len(df), dtype=np.float32)

    if "from_bank" in df.columns and "to_bank" in df.columns:
        fb_raw = _require_non_empty_strings(df["from_bank"], "from_bank")
        tb_raw = _require_non_empty_strings(df["to_bank"], "to_bank")
        unique_banks = pd.unique(pd.concat([fb_raw, tb_raw]))
        bank_map = {code: _format_bank_code(code) for code in unique_banks}
        is_cross_bank = (fb_raw.map(bank_map) != tb_raw.map(bank_map)).astype(np.float32).to_numpy()
    else:
        is_cross_bank = np.zeros(len(df), dtype=np.float32)

    feats = {
        **ev_feats,
        "dst_amt_log_mad_z": dst_mad_z,
        "src_amt_log_mad_z": src_mad_z,
        "dst_in_unique_senders_3d": dst_uniq_3d,
        "src_out_unique_rcvr_3d": src_uniq_3d,
        "is_cross_currency": is_cross_cur,
        "is_cross_bank": is_cross_bank,
    }
    feat_df = pd.DataFrame(feats, index=df.index)[BEHAVIOUR_FEATURE_COLS]
    return pd.concat([df, feat_df], axis=1), list(BEHAVIOUR_FEATURE_COLS)
