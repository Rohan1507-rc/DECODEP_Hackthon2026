"""Leakage-safe Peer Group Intelligence features and investigation summaries.

Methodology (Revision 2 + LOAO equal-account weighting):
- **Prequential expanding-window snapshots** inside `train_df`: every transaction
  in bucket `b_k` is scored strictly against peer observations from earlier
  buckets (`bucket(ts) < b_k`, guaranteeing `prior_ts < current_ts` and full
  same-timestamp batch isolation). Bucket `b_0` emits neutral `0.0`.
- **Frozen training-only baseline** for `valid_df` / `test_df`: validation and
  test rows never update or influence peer reference distributions, while each
  account's own causal prior features (`cnt_prior`, bursts, etc.) may advance
  normally through the chronological stream.
- **Equal account-level weighting:** each account contributes at most ONE
  representative observation (its median inside `(role, tier[, currency], metric)`)
  so a single high-volume hub cannot dominate cohort statistics.
- **Exact leave-one-account-out (LOAO) self-exclusion:** an account is always
  removed from its own peer reference distribution before computing median/MAD.
  After removing the account, at least `min_peer_size` OTHER accounts must remain;
  otherwise the metric falls back cleanly through the hierarchy.
- **Currency isolation & label independence:** monetary metrics use double-entry
  leg currencies (`payment_currency`/`amount_paid` for `src`;
  `receiving_currency`/`amount_received` for `dst`), normalised case-insensitively,
  and never fall back across currencies. Labels (`is_laundering`, `pattern`) are
  never accessed.

WARNING: Do NOT pass `fit_peer_baseline(train_df)` into
`transform_peer_features(train_df, baseline)` to generate training features —
that would leak future training rows into earlier training rows. Always use
`build_train_peer_features(train_df)` for training data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .graph_features import _currency_series, _flow_sides

PEER_FEATURE_COLS = [
    "src_burst_3d_peer_z",
    "dst_burst_3d_peer_z",
    "src_velocity_peer_z",
    "dst_velocity_peer_z",
    "src_unique_cp_3d_peer_z",
    "dst_unique_cp_3d_peer_z",
    "src_amt_currency_peer_z",
    "dst_amt_currency_peer_z",
    "src_gap_peer_z",
]

TIER_ORDER = ("new", "low", "medium", "high", "whale")
_TIER_RANK = {t: i for i, t in enumerate(TIER_ORDER)}
_MAD_SCALE_CONSISTENCY = 1.4826
_Z_CLIP = 10.0

_MIN_SCALE = {
    "burst_3d": 1.0,
    "unique_cp_3d": 1.0,
    "velocity": 0.25,
    "log_amt": 0.25,
    "gap": 0.25,
}

# (output_col, role, metric, source_col, is_monetary, zero_if_new)
_METRIC_SPECS: tuple[tuple[str, str, str, str, bool, bool], ...] = (
    ("src_burst_3d_peer_z", "src", "burst_3d", "src_out_burst", False, True),
    ("dst_burst_3d_peer_z", "dst", "burst_3d", "dst_in_burst", False, True),
    ("src_velocity_peer_z", "src", "velocity", "src_out_velocity_ratio", False, True),
    ("dst_velocity_peer_z", "dst", "velocity", "dst_in_velocity_ratio", False, True),
    ("src_unique_cp_3d_peer_z", "src", "unique_cp_3d", "src_out_unique_rcvr_3d", False, True),
    ("dst_unique_cp_3d_peer_z", "dst", "unique_cp_3d", "dst_in_unique_senders_3d", False, True),
    ("src_amt_currency_peer_z", "src", "log_amt", "_src_log_amt", True, False),
    ("dst_amt_currency_peer_z", "dst", "log_amt", "_dst_log_amt", True, False),
    ("src_gap_peer_z", "src", "gap", "src_hours_since_prev_log", False, True),
)

_REQUIRED_COLS = (
    "ts",
    "from_account",
    "to_account",
    "amount",
    "src_out_cnt_prior",
    "dst_in_cnt_prior",
    "src_out_burst",
    "dst_in_burst",
    "src_out_velocity_ratio",
    "dst_in_velocity_ratio",
    "src_out_unique_rcvr_3d",
    "dst_in_unique_senders_3d",
    "src_hours_since_prev_log",
)


@dataclass(frozen=True)
class PeerStat:
    """Robust median/MAD summary over equal-weighted account-level peer values."""

    median: float
    scale: float
    count: int


@dataclass(frozen=True)
class PeerBaseline:
    """Frozen, label-free peer reference distributions supporting exact LOAO lookup.

    Each key maps to `(sorted_account_ids, account_medians)` so any account can be
    excluded exactly from its own peer reference group.
    """

    cohort_stats: dict[tuple, PeerStat] = field(default_factory=dict)
    cohort_accounts: dict[tuple, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    cohort_account_index: dict[tuple, dict[str, int]] = field(default_factory=dict)
    min_peer_size: int = 30
    fallback_counts: dict[str, int] = field(default_factory=dict)


def _activity_tiers(prior_counts: np.ndarray) -> np.ndarray:
    """Map strictly prior activity counts to interpretable peer tiers."""
    c = prior_counts.astype(np.int64, copy=False)
    out = np.full(len(c), "whale", dtype=object)
    out[c < 100] = "high"
    out[c < 25] = "medium"
    out[c < 5] = "low"
    out[c <= 0] = "new"
    return out


def _compute_peer_stat_sorted(sorted_vals: np.ndarray, min_scale: float) -> PeerStat:
    """Exact median/MAD from a pre-sorted finite float64 array (no copy or partition)."""
    m = len(sorted_vals)
    mid = m // 2
    med = float(sorted_vals[mid]) if m % 2 == 1 else 0.5 * (
        float(sorted_vals[mid - 1]) + float(sorted_vals[mid])
    )
    mad = _mad_from_sorted(sorted_vals, med, excluded_pos=-1)
    scale = max(_MAD_SCALE_CONSISTENCY * mad, min_scale)
    return PeerStat(median=med, scale=scale, count=m)


def _mad_from_sorted(sorted_vals: np.ndarray, med: float, excluded_pos: int) -> float:
    """Exact MAD over sorted_vals (optionally excluding one index) in O(log m) time.

    Splitting at `med` produces two non-decreasing distance sequences: left values
    moving outward downward from `med`, and right values moving outward upward.
    The median absolute deviation is the order statistic of their merged union.
    """
    m = len(sorted_vals)
    n = m - (1 if excluded_pos >= 0 else 0)
    if n <= 0:
        return 0.0

    split = int(sorted_vals.searchsorted(med, side="left"))
    pos = excluded_pos
    has_left_excl = 0 <= pos < split
    has_right_excl = pos >= split
    l_len = split - (1 if has_left_excl else 0)
    r_len = (m - split) - (1 if has_right_excl else 0)
    l_above = (split - 1 - pos) if has_left_excl else 0
    r_below = (pos - split) if has_right_excl else 0
    vals = sorted_vals
    inf = float("inf")

    def get_l(i: int) -> float:
        if has_left_excl and i >= l_above:
            raw = split - 2 - i
        else:
            raw = split - 1 - i
        return med - float(vals[raw])

    def get_r(j: int) -> float:
        if has_right_excl and j >= r_below:
            raw = split + j + 1
        else:
            raw = split + j
        return float(vals[raw]) - med

    def kth(k: int) -> float:
        lo = max(0, k + 1 - r_len)
        hi = min(l_len, k + 1)
        while lo <= hi:
            i = (lo + hi) // 2
            j = k + 1 - i
            l_left = get_l(i - 1) if i > 0 else -inf
            l_right = get_l(i) if i < l_len else inf
            r_left = get_r(j - 1) if j > 0 else -inf
            r_right = get_r(j) if j < r_len else inf
            if l_left > r_right:
                hi = i - 1
            elif r_left > l_right:
                lo = i + 1
            else:
                return l_left if l_left >= r_left else r_left
        raise RuntimeError("Unreachable state in sorted order-statistic search.")

    if n % 2 == 1:
        return kth(n // 2)
    return 0.5 * (kth(n // 2 - 1) + kth(n // 2))


def _loao_peer_stat(sorted_vals: np.ndarray, pos: int, min_scale: float) -> PeerStat:
    """Exact leave-one-account-out median/MAD without copying `sorted_vals`."""
    n = len(sorted_vals) - 1
    mid = n // 2

    def elem(k: int) -> float:
        return float(sorted_vals[k if k < pos else k + 1])

    med = elem(mid) if n % 2 == 1 else 0.5 * (elem(mid - 1) + elem(mid))
    mad = _mad_from_sorted(sorted_vals, med, excluded_pos=pos)
    scale = max(_MAD_SCALE_CONSISTENCY * mad, min_scale)
    return PeerStat(median=med, scale=scale, count=n)


def _normalise_currency_key(series: pd.Series | None, n: int) -> np.ndarray:
    if series is None:
        return np.full(n, "unspecified", dtype=object)
    return series.str.strip().str.casefold().to_numpy(dtype=object)


def _validate_and_prepare(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Validate required inputs are present and finite, returning working arrays."""
    missing = [col for col in _REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for peer features: {missing}.")

    # Explicitly reject missing/blank currency strings when columns exist.
    out_cur, in_cur, out_amt, in_amt = _flow_sides(df)
    if "payment_currency" in df.columns:
        _currency_series(df, "payment_currency")
    if "receiving_currency" in df.columns:
        _currency_series(df, "receiving_currency")

    ts = df["ts"]
    if ts.isna().any():
        raise ValueError("Missing or unparseable timestamps found in 'ts'.")

    for col in ("from_account", "to_account"):
        s = df[col]
        if s.isna().any() or (s.astype(str).str.strip() == "").any():
            raise ValueError(f"Missing or blank values found in '{col}'.")

    if not np.isfinite(out_amt).all() or (out_amt < 0).any():
        raise ValueError("Column 'amount' / 'amount_paid' must be finite and non-negative.")
    if not np.isfinite(in_amt).all() or (in_amt < 0).any():
        raise ValueError("Column 'amount_received' must be finite and non-negative.")

    numeric_cols = [
        "src_out_cnt_prior",
        "dst_in_cnt_prior",
        "src_out_burst",
        "dst_in_burst",
        "src_out_velocity_ratio",
        "dst_in_velocity_ratio",
        "src_out_unique_rcvr_3d",
        "dst_in_unique_senders_3d",
        "src_hours_since_prev_log",
    ]
    data: dict[str, np.ndarray] = {}
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in required feature '{col}'.")
        data[col] = arr

    for col in ("src_out_cnt_prior", "dst_in_cnt_prior"):
        arr = data[col]
        if (arr < 0).any() or (arr != np.floor(arr)).any():
            raise ValueError(
                f"Prior activity count '{col}' must contain only non-negative integers."
            )

    n = len(df)
    data["_src_acct"] = df["from_account"].astype(str).to_numpy(dtype=object)
    data["_dst_acct"] = df["to_account"].astype(str).to_numpy(dtype=object)
    data["_src_tier"] = _activity_tiers(data["src_out_cnt_prior"])
    data["_dst_tier"] = _activity_tiers(data["dst_in_cnt_prior"])
    data["_src_cur"] = _normalise_currency_key(out_cur, n)
    data["_dst_cur"] = _normalise_currency_key(in_cur, n)
    data["_src_log_amt"] = np.log1p(out_amt)
    data["_dst_log_amt"] = np.log1p(in_amt)
    return data


def _add_cohort_entries(
    accts: np.ndarray,
    vals: np.ndarray,
    cohort_key: tuple,
    min_scale: float,
    cohort_stats: dict[tuple, PeerStat],
    cohort_accounts: dict[tuple, tuple[np.ndarray, np.ndarray]],
    cohort_account_index: dict[tuple, dict[str, int]],
) -> None:
    """Collapse raw rows to ONE median per account, sorted ascending for O(log m) LOAO."""
    if len(vals) == 0:
        return
    acct_med = pd.Series(vals, dtype=np.float64).groupby(accts, sort=True).median()
    if len(acct_med) == 0:
        return
    raw_ids = acct_med.index.to_numpy(dtype=object)
    raw_vals = acct_med.to_numpy(dtype=np.float64)
    val_order = np.argsort(raw_vals, kind="mergesort")
    acct_ids = raw_ids[val_order]
    med_vals = raw_vals[val_order]
    acct_ids.setflags(write=False)
    med_vals.setflags(write=False)
    cohort_accounts[cohort_key] = (acct_ids, med_vals)
    cohort_account_index[cohort_key] = {aid: i for i, aid in enumerate(acct_ids)}
    cohort_stats[cohort_key] = _compute_peer_stat_sorted(med_vals, min_scale)


def _fit_from_prepared(
    data: dict[str, np.ndarray],
    mask: np.ndarray | None,
    min_peer_size: int,
) -> PeerBaseline:
    """Fit label-free peer distributions directly from validated working arrays."""
    cohort_stats: dict[tuple, PeerStat] = {}
    cohort_accounts: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    cohort_account_index: dict[tuple, dict[str, int]] = {}

    for _out_col, role, metric, src_col, is_monetary, zero_if_new in _METRIC_SPECS:
        accts = data[f"_{role}_acct"] if mask is None else data[f"_{role}_acct"][mask]
        tiers = data[f"_{role}_tier"] if mask is None else data[f"_{role}_tier"][mask]
        vals = data[src_col] if mask is None else data[src_col][mask]
        min_scale = _MIN_SCALE[metric]

        if metric == "gap":
            valid_mask = vals >= 0.0
        elif zero_if_new:
            valid_mask = tiers != "new"
        else:
            valid_mask = np.ones(len(vals), dtype=bool)

        if not valid_mask.any():
            continue

        a_v = accts[valid_mask]
        t_v = tiers[valid_mask]
        x_v = vals[valid_mask]

        if is_monetary:
            cur_all = data[f"_{role}_cur"] if mask is None else data[f"_{role}_cur"][mask]
            c_v = cur_all[valid_mask]
            for cur in sorted(set(c_v)):
                cm = c_v == cur
                _add_cohort_entries(
                    a_v[cm], x_v[cm], (role, "ALL", cur, metric), min_scale,
                    cohort_stats, cohort_accounts, cohort_account_index,
                )
                for tier in sorted(set(t_v[cm])):
                    tm = cm & (t_v == tier)
                    _add_cohort_entries(
                        a_v[tm], x_v[tm], (role, tier, cur, metric), min_scale,
                        cohort_stats, cohort_accounts, cohort_account_index,
                    )
        else:
            _add_cohort_entries(
                a_v, x_v, (role, "ALL", metric), min_scale,
                cohort_stats, cohort_accounts, cohort_account_index,
            )
            for tier in sorted(set(t_v)):
                tm = t_v == tier
                _add_cohort_entries(
                    a_v[tm], x_v[tm], (role, tier, metric), min_scale,
                    cohort_stats, cohort_accounts, cohort_account_index,
                )

    return PeerBaseline(
        cohort_stats=cohort_stats,
        cohort_accounts=cohort_accounts,
        cohort_account_index=cohort_account_index,
        min_peer_size=min_peer_size,
    )


def fit_peer_baseline(train_df: pd.DataFrame, min_peer_size: int = 30) -> PeerBaseline:
    """Fit label-free, equal-account-weighted peer reference distributions.

    WARNING: This is a building block for `build_train_peer_features()` and for
    producing the final frozen baseline applied to `valid_df` / `test_df`. Never
    transform `train_df` with a baseline fitted on all of `train_df`.
    """
    if min_peer_size < 1:
        raise ValueError("min_peer_size must be at least 1.")
    if len(train_df) == 0:
        return PeerBaseline(min_peer_size=min_peer_size)

    data = _validate_and_prepare(train_df)
    return _fit_from_prepared(data, mask=None, min_peer_size=min_peer_size)


def _resolve_loao_stat(
    baseline: PeerBaseline,
    cohort_key: tuple,
    fallback_key: tuple,
    account: str,
    min_scale: float,
    loao_cache: dict[tuple, PeerStat | None],
) -> tuple[PeerStat | None, bool]:
    """Return exact leave-one-account-out PeerStat (with hierarchical fallback)."""
    for idx_key, candidate in enumerate((cohort_key, fallback_key)):
        full_stat = baseline.cohort_stats.get(candidate)
        if full_stat is None:
            continue
        pos = baseline.cohort_account_index[candidate].get(account)
        if pos is None:
            # Account is not in this cohort: full cohort already excludes it.
            if full_stat.count >= baseline.min_peer_size:
                return full_stat, idx_key == 1
            continue
        # Account is in cohort: exclude its representative observation exactly.
        if full_stat.count - 1 < baseline.min_peer_size:
            continue
        cache_key = (candidate, account)
        if cache_key not in loao_cache:
            _, med_vals = baseline.cohort_accounts[candidate]
            loao_cache[cache_key] = _loao_peer_stat(med_vals, pos, min_scale)
        return loao_cache[cache_key], idx_key == 1
    return None, True


def _transform_prepared(
    data: dict[str, np.ndarray],
    n: int,
    baseline: PeerBaseline,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Compute all 9 peer-relative z-scores from validated working arrays."""
    out: dict[str, np.ndarray] = {}
    fallbacks: dict[str, int] = {}
    loao_cache: dict[tuple, PeerStat | None] = {}

    for out_col, role, metric, src_col, is_monetary, zero_if_new in _METRIC_SPECS:
        z = np.zeros(n, dtype=np.float32)
        if n == 0 or not baseline.cohort_stats:
            out[out_col] = z
            fallbacks[out_col] = n
            continue

        accts = data[f"_{role}_acct"]
        tiers = data[f"_{role}_tier"]
        vals = data[src_col]
        curs = data[f"_{role}_cur"] if is_monetary else None
        min_scale = _MIN_SCALE[metric]
        fb_count = 0

        # Resolve per unique (account, tier[, currency]) tuple once for speed.
        stat_cache: dict[tuple, tuple[PeerStat | None, bool]] = {}
        for i in range(n):
            if metric == "gap" and vals[i] < 0.0:
                continue
            if zero_if_new and tiers[i] == "new":
                continue

            acct = accts[i]
            tier = tiers[i]
            if is_monetary:
                cur = curs[i]
                ckey = (role, tier, cur, metric)
                fkey = (role, "ALL", cur, metric)
            else:
                ckey = (role, tier, metric)
                fkey = (role, "ALL", metric)

            lkey = (ckey, acct)
            resolved = stat_cache.get(lkey)
            if resolved is None:
                resolved = _resolve_loao_stat(
                    baseline, ckey, fkey, acct, min_scale, loao_cache
                )
                stat_cache[lkey] = resolved

            stat, used_fallback = resolved
            if used_fallback:
                fb_count += 1
            if stat is not None:
                raw_z = (float(vals[i]) - stat.median) / stat.scale
                if raw_z > _Z_CLIP:
                    z[i] = _Z_CLIP
                elif raw_z < -_Z_CLIP:
                    z[i] = -_Z_CLIP
                else:
                    z[i] = raw_z

        if not np.isfinite(z).all():
            raise ValueError(f"Non-finite output produced for peer feature '{out_col}'.")
        out[out_col] = z
        fallbacks[out_col] = fb_count

    return out, fallbacks


def transform_peer_features(
    df: pd.DataFrame,
    baseline: PeerBaseline,
) -> tuple[pd.DataFrame, list[str]]:
    """Transform `df` against a FROZEN `train_df`-only `PeerBaseline`.

    Intended for `valid_df` and `test_df` (never for the same `train_df` that
    fitted `baseline`). Exact LOAO self-exclusion still prevents any account
    present during training from influencing its own peer reference statistics.
    """
    n = len(df)
    if n == 0:
        empty_feats = {c: np.zeros(0, dtype=np.float32) for c in PEER_FEATURE_COLS}
        return pd.concat([df.copy(), pd.DataFrame(empty_feats, index=df.index)], axis=1), list(
            PEER_FEATURE_COLS
        )

    data = _validate_and_prepare(df)
    feat_arrays, _ = _transform_prepared(data, n, baseline)
    feat_df = pd.DataFrame(feat_arrays, index=df.index)[PEER_FEATURE_COLS]
    return pd.concat([df, feat_df], axis=1), list(PEER_FEATURE_COLS)


def build_train_peer_features(
    train_df: pd.DataFrame,
    bucket: str | None = "1D",
    min_peer_size: int = 30,
) -> tuple[pd.DataFrame, list[str], PeerBaseline]:
    """Build strictly causal prequential peer features for `train_df`.

    Each bucket `b_k` is scored strictly against peer statistics constructed
    from earlier completed buckets (`bucket(ts) < b_k`), guaranteeing
    `prior_ts < current_ts` and full same-timestamp isolation. Returns the
    augmented training frame, feature list, and the final frozen `train_df`-only
    `PeerBaseline` for transforming `valid_df` and `test_df`.
    """
    if min_peer_size < 1:
        raise ValueError("min_peer_size must be at least 1.")

    sorted_df = train_df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    n = len(sorted_df)
    if n == 0:
        empty_feats = {c: np.zeros(0, dtype=np.float32) for c in PEER_FEATURE_COLS}
        empty_base = PeerBaseline(min_peer_size=min_peer_size)
        return pd.concat([sorted_df, pd.DataFrame(empty_feats)], axis=1), list(
            PEER_FEATURE_COLS
        ), empty_base

    # Validate upfront before stepping through buckets.
    data = _validate_and_prepare(sorted_df)
    buckets = sorted_df["ts"].dt.floor(bucket) if bucket is not None else sorted_df["ts"]
    unique_buckets = sorted(buckets.unique())

    out_arrays = {c: np.zeros(n, dtype=np.float32) for c in PEER_FEATURE_COLS}
    total_fallbacks = {c: 0 for c in PEER_FEATURE_COLS}

    bucket_arr = buckets.to_numpy()
    for b_idx, b_val in enumerate(unique_buckets):
        cur_mask = bucket_arr == b_val
        cur_idx = np.flatnonzero(cur_mask)
        if b_idx == 0:
            # Cold-start bucket: no strictly prior bucket exists -> neutral 0.0.
            for c in PEER_FEATURE_COLS:
                total_fallbacks[c] += len(cur_idx)
            continue

        prior_mask = bucket_arr < b_val
        snapshot = _fit_from_prepared(data, mask=prior_mask, min_peer_size=min_peer_size)
        cur_data = {k: v[cur_idx] for k, v in data.items()}
        feat_chunk, fb_chunk = _transform_prepared(cur_data, len(cur_idx), snapshot)
        for c in PEER_FEATURE_COLS:
            out_arrays[c][cur_idx] = feat_chunk[c]
            total_fallbacks[c] += fb_chunk[c]

    final_base = _fit_from_prepared(data, mask=None, min_peer_size=min_peer_size)
    final_base = PeerBaseline(
        cohort_stats=final_base.cohort_stats,
        cohort_accounts=final_base.cohort_accounts,
        cohort_account_index=final_base.cohort_account_index,
        min_peer_size=final_base.min_peer_size,
        fallback_counts=total_fallbacks,
    )
    feat_df = pd.DataFrame(out_arrays, index=sorted_df.index)[PEER_FEATURE_COLS]
    return pd.concat([sorted_df, feat_df], axis=1), list(PEER_FEATURE_COLS), final_base


def _resolve_cohort_support(
    baseline: PeerBaseline,
    account: str,
    role: str,
    tier: str,
    metric: str,
    currency: str,
    is_monetary: bool,
    zero_if_new: bool,
) -> tuple[tuple | None, int, bool]:
    """Resolve exact `(cohort_key, loao_peer_count, used_fallback)` using scoring rules.

    Returns `(None, 0, False)` when a new-account rule suppressed scoring and
    `(None, 0, True)` when no eligible peer cohort remains after LOAO exclusion.
    """
    if zero_if_new and tier == "new":
        return None, 0, False
    if is_monetary:
        ckey: tuple = (role, tier, currency, metric)
        fkey: tuple = (role, "ALL", currency, metric)
    else:
        ckey = (role, tier, metric)
        fkey = (role, "ALL", metric)

    for used_fb, cand in ((False, ckey), (True, fkey)):
        stat = baseline.cohort_stats.get(cand)
        if stat is None:
            continue
        in_cohort = account in baseline.cohort_account_index.get(cand, {})
        effective_n = stat.count - (1 if in_cohort else 0)
        if effective_n >= baseline.min_peer_size:
            return cand, effective_n, used_fb
    return None, 0, True


_METRIC_LABELS = {
    "burst_3d": "burst",
    "velocity": "velocity",
    "unique_cp_3d": "unique_cp",
    "log_amt": "amount",
    "gap": "gap",
}


def _format_peer_reason(
    tier: str,
    role: str,
    metric: str,
    currency: str,
    cohort_n: int,
    used_fallback: bool,
    metric_zs: dict[str, float],
) -> str:
    label = _METRIC_LABELS[metric]
    ctx = f"{role} {label} [{currency}]" if metric == "log_amt" else f"{role} {label}"
    if used_fallback and cohort_n > 0:
        ctx = f"{ctx} fallback ALL"
    if cohort_n == 0:
        return f"{tier} tier ({ctx}, no eligible peer cohort; peers n=0)"

    ranked = sorted(
        ((name, val) for name, val in metric_zs.items() if val >= 2.0),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return f"{tier} tier ({ctx}, peers n={cohort_n}): within normal peer range"
    parts = [f"{name} +{val:.1f}z" for name, val in ranked[:3]]
    return f"{tier} tier ({ctx}, peers n={cohort_n}): unusual vs peers ({', '.join(parts)})"


def account_peer_summary(
    df_with_peer: pd.DataFrame,
    baseline: PeerBaseline,
) -> pd.DataFrame:
    """Retrospective account-level peer summary for investigators (NOT a model input).

    Preserves each transaction's exact role, prior activity tier, metric, and
    leg-matched currency when attributing the strongest anomaly, and resolves
    `peer_cohort_n` with the same fallback hierarchy and LOAO minimum-size rules
    as feature scoring. Uses only the frozen training-only `PeerBaseline`.
    """
    missing = [
        c for c in (
            "from_account", "to_account", "src_out_cnt_prior",
            "dst_in_cnt_prior", *PEER_FEATURE_COLS,
        )
        if c not in df_with_peer.columns
    ]
    if missing:
        raise ValueError(f"Missing required columns for account_peer_summary: {missing}.")
    if len(df_with_peer) == 0:
        return pd.DataFrame(columns=[
            "account", "peer_tier", "peer_cohort_n",
            "max_burst_peer_z", "max_velocity_peer_z", "max_unique_cp_peer_z",
            "max_amt_peer_z", "max_gap_peer_z", "peer_outlier_score", "peer_reason",
        ])

    n = len(df_with_peer)
    src_accts = df_with_peer["from_account"].astype(str).to_numpy(dtype=object)
    dst_accts = df_with_peer["to_account"].astype(str).to_numpy(dtype=object)
    src_tiers = _activity_tiers(df_with_peer["src_out_cnt_prior"].to_numpy(dtype=np.float64))
    dst_tiers = _activity_tiers(df_with_peer["dst_in_cnt_prior"].to_numpy(dtype=np.float64))

    # Match `_flow_sides()` currency-leg semantics exactly without requiring raw amounts.
    out_cur = _currency_series(df_with_peer, "payment_currency")
    if "receiving_currency" in df_with_peer.columns and "amount_received" in df_with_peer.columns:
        in_cur = _currency_series(df_with_peer, "receiving_currency")
    else:
        in_cur = out_cur
    src_curs = _normalise_currency_key(out_cur, n)
    dst_curs = _normalise_currency_key(in_cur, n)
    has_gap = "src_hours_since_prev_log" in df_with_peer.columns
    src_gap_vals = (
        df_with_peer["src_hours_since_prev_log"].to_numpy(dtype=np.float64)
        if has_gap
        else None
    )

    # Reduce each metric to each account's single highest-z event, keeping exact context.
    per_metric_frames = []
    metric_max: dict[str, pd.Series] = {}
    for spec_idx, (out_col, role, metric, _src_col, is_monetary, zero_if_new) in enumerate(
        _METRIC_SPECS
    ):
        accts = src_accts if role == "src" else dst_accts
        tiers = src_tiers if role == "src" else dst_tiers
        curs = src_curs if role == "src" else dst_curs
        zs = df_with_peer[out_col].to_numpy(dtype=np.float64)

        ev = pd.DataFrame({
            "account": accts,
            "role": role,
            "tier": tiers,
            "tier_rank": pd.Series(tiers).map(_TIER_RANK).to_numpy(dtype=np.int64),
            "metric": metric,
            "currency": curs if is_monetary else "",
            "is_monetary": is_monetary,
            "zero_if_new": zero_if_new,
            "spec_idx": spec_idx,
            "z": zs,
            "is_eligible": (src_gap_vals >= 0.0) if (metric == "gap" and src_gap_vals is not None)
            else (~(tiers == "new") if zero_if_new else True),
        })
        top_ev = (
            ev.sort_values(
                ["account", "z", "is_eligible", "tier_rank"],
                ascending=[True, False, False, False],
                kind="mergesort",
            )
            .drop_duplicates(subset=["account"], keep="first")
        )
        per_metric_frames.append(top_ev)

        label = _METRIC_LABELS[metric]
        m_series = top_ev.set_index("account")["z"]
        if label in metric_max:
            metric_max[label] = metric_max[label].combine(m_series, max, fill_value=0.0)
        else:
            metric_max[label] = m_series

    candidates = pd.concat(per_metric_frames, ignore_index=True)
    # Pick the single observation driving each account's strongest peer deviation.
    # For ties at z==0.0, resolve LOAO cohort eligibility before breaking by tier.
    best_by_account: dict[str, tuple] = {}
    for row in candidates.itertuples(index=False):
        ckey, cohort_n, used_fb = (
            _resolve_cohort_support(
                baseline,
                row.account,
                row.role,
                row.tier,
                row.metric,
                row.currency,
                bool(row.is_monetary),
                bool(row.zero_if_new),
            )
            if row.is_eligible
            else (None, 0, False)
        )
        rank_key = (
            float(row.z),
            1 if cohort_n > 0 else 0,
            0 if used_fb else 1,
            int(row.tier_rank),
            -int(row.spec_idx),
        )
        prev = best_by_account.get(row.account)
        if prev is None or rank_key > prev[0]:
            best_by_account[row.account] = (rank_key, row, ckey, cohort_n, used_fb)

    recs = []
    for acct in sorted(best_by_account):
        _rk, best, _ckey, cohort_n, used_fb = best_by_account[acct]
        metric_zs = {
            name: float(metric_max[name].get(acct, 0.0))
            for name in ("burst", "velocity", "unique_cp", "amount", "gap")
        }
        top2 = sorted((max(v, 0.0) for v in metric_zs.values()), reverse=True)[:2]
        outlier = float(np.tanh(np.mean(top2) / 4.0))
        recs.append({
            "account": acct,
            "peer_tier": str(best.tier),
            "peer_cohort_n": int(cohort_n),
            "max_burst_peer_z": metric_zs["burst"],
            "max_velocity_peer_z": metric_zs["velocity"],
            "max_unique_cp_peer_z": metric_zs["unique_cp"],
            "max_amt_peer_z": metric_zs["amount"],
            "max_gap_peer_z": metric_zs["gap"],
            "peer_outlier_score": outlier,
            "peer_reason": _format_peer_reason(
                str(best.tier),
                str(best.role),
                str(best.metric),
                str(best.currency),
                int(cohort_n),
                bool(used_fb),
                metric_zs,
            ),
        })
    return (
        pd.DataFrame(recs)
        .sort_values(["peer_outlier_score", "account"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
