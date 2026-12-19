"""Graph construction and features for money-mule network detection.

Two kinds of feature, kept deliberately separate, because they have different rules
and different deployment stories:

1. Streaming features (`prior_features`) describe an account's history *strictly
   before* the current transfer: distinct counterparties and amounts so far, its
   pass-through ratio, and crucially the burst counts (counterparties arriving in a
   short trailing window) that separate a mule hub from a legit account of the same
   total degree. These use no future information, so they are what a real-time monitor
   could score on. This is the graph version of the strictly-before discipline.

2. Retrospective features (`account_summary`) describe an account over a whole window
   for an investigator: peak burst, and a u-turn measure (does an outflow closely match
   money that just arrived). They are not leakage-safe for real-time scoring and are not
   model inputs; they support the investigation view and the evaluation.

`candidate_networks` surfaces groups to investigate. A real transaction graph is one
giant weakly connected component, so components of the raw graph are useless. We flag
accounts by typology-specific structure, then take components of the transfers among
them, plus the ego network of each flagged hub to recover star rings (fan-in, fan-out)
whose one-shot members have no signature on their own.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "amount_log",
    "src_out_cnt_prior", "src_out_deg_prior", "src_amt_out_prior",
    "dst_in_cnt_prior", "dst_in_deg_prior", "dst_amt_in_prior",
    "dst_amt_out_prior", "dst_passthrough_prior", "amt_to_dst_mean_prior",
    "dst_in_burst", "src_out_burst", "src_recent_in_ratio",
    "hour",
]


def build_account_graph(df: pd.DataFrame) -> nx.MultiDiGraph:
    """Directed multigraph: accounts are nodes, transfers are timestamped edges."""
    g = nx.MultiDiGraph()
    for r in df.itertuples(index=False):
        g.add_edge(r.from_account, r.to_account, ts=r.ts, amount=r.amount,
                   is_laundering=int(r.is_laundering))
    return g


def _prior_count_and_sum(
    key: pd.Series, ts: np.ndarray, value: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Count (and optional sum) of rows with the same key and strictly earlier timestamp.

    Using searchsorted(..., side="left") ensures simultaneous events never see each other
    regardless of input row order.
    """
    n = len(key)
    k = key.to_numpy()
    order = np.lexsort((ts, k))
    k_s, ts_s = k[order], ts[order]
    val_s = value[order] if value is not None else None

    cnt_s = np.zeros(n, dtype=np.int64)
    sum_s = np.zeros(n, dtype=np.float64)
    bounds = np.flatnonzero(np.r_[True, k_s[1:] != k_s[:-1], True])
    for gi in range(len(bounds) - 1):
        a, b = bounds[gi], bounds[gi + 1]
        gts = ts_s[a:b]
        left_strict = np.searchsorted(gts, gts, side="left")
        cnt_s[a:b] = left_strict
        if val_s is not None:
            p_val = np.r_[0.0, np.cumsum(val_s[a:b])]
            sum_s[a:b] = p_val[left_strict]

    cnt = np.empty(n, dtype=np.int64)
    cnt[order] = cnt_s
    total = np.empty(n, dtype=np.float64)
    total[order] = sum_s
    return cnt, total


def _prior_distinct(key: pd.Series, value: pd.Series, ts: np.ndarray) -> np.ndarray:
    """Count distinct `value` per `key` whose earliest timestamp is strictly before row `ts`."""
    n = len(key)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    k = key.to_numpy()
    v = value.to_numpy()
    # A counterparty is known before time t iff its first-seen timestamp is < t.
    first_seen = (
        pd.DataFrame({"k": k, "v": v, "ts": ts})
        .groupby(["k", "v"], sort=False)["ts"]
        .min()
        .reset_index()
    )
    fk = first_seen["k"].to_numpy()
    fts = first_seen["ts"].to_numpy("datetime64[ns]")
    f_order = np.lexsort((fts, fk))
    fk_s, fts_s = fk[f_order], fts[f_order]
    f_bounds = np.flatnonzero(np.r_[True, fk_s[1:] != fk_s[:-1], True])
    first_by_key = {
        fk_s[f_bounds[i]]: fts_s[f_bounds[i]:f_bounds[i + 1]]
        for i in range(len(f_bounds) - 1)
    }

    out = np.zeros(n, dtype=np.int64)
    order = np.lexsort((ts, k))
    k_s, ts_s = k[order], ts[order]
    bounds = np.flatnonzero(np.r_[True, k_s[1:] != k_s[:-1], True])
    for gi in range(len(bounds) - 1):
        a, b = bounds[gi], bounds[gi + 1]
        seen_ts = first_by_key.get(k_s[a])
        if seen_ts is not None:
            out[order[a:b]] = np.searchsorted(seen_ts, ts_s[a:b], side="left")
    return out


def _currency_series(df: pd.DataFrame, col: str = "payment_currency") -> pd.Series | None:
    """Return validated currency codes if present, else None for unitless fixtures."""
    if col not in df.columns:
        return None
    cur = df[col]
    if cur.isna().any() or (cur.astype(str).str.strip() == "").any():
        raise ValueError(f"Missing or empty values found in '{col}'.")
    return cur.astype(str).str.strip()


def _key_with_currency(key: pd.Series, currency: pd.Series | None) -> pd.Series:
    """Scope monetary aggregations by (account, currency) so currencies never mix."""
    if currency is None:
        return key
    # Null-byte delimiter avoids collisions with account IDs containing '|' or '-'.
    return key.astype(str) + "\x00" + currency


def _flow_sides(
    df: pd.DataFrame,
) -> tuple[pd.Series | None, pd.Series | None, np.ndarray, np.ndarray]:
    """Return (out_currency, in_currency, out_amount, in_amount) aligned to df.

    Uses receiving_currency/amount_received for inflow legs when both columns exist,
    so cross-currency transfers credit the receiver in the currency they actually received.
    """
    out_cur = _currency_series(df, "payment_currency")
    out_amt = df["amount"].to_numpy(float)
    if "receiving_currency" in df.columns and "amount_received" in df.columns:
        in_cur = _currency_series(df, "receiving_currency")
        in_amt = df["amount_received"].to_numpy(float)
    else:
        in_cur = out_cur
        in_amt = out_amt
    return out_cur, in_cur, out_amt, in_amt


def _prior_flows(df: pd.DataFrame, window: str = "3D") -> dict[str, np.ndarray]:
    """Per-transfer flow features for both endpoints, strictly before the transfer.

    When `payment_currency` is present, monetary flows are scoped per
    (account, currency) so amounts in different currencies are never combined.
    Counts (`dst_in_burst`, `src_out_burst`) stay currency-independent.

    Built from a per-account event log: each transfer is one inflow event at the
    receiver and one outflow event at the sender, so both roles of an account are
    captured. Returns arrays aligned to df rows:

      dst_cum_in, dst_cum_out   receiver's prior inflow / outflow (currency-scoped)
      dst_in_burst              receiver's inflow COUNT in [ts - w, ts) (fan-in)
      src_out_burst             sender's outflow COUNT in [ts - w, ts) (fan-out)
      src_recent_in             sender's prior inflow AMOUNT in [ts - w, ts) (u-turn)
    """
    n = len(df)
    w = pd.Timedelta(window)
    out_cur, in_cur, out_amt, in_amt = _flow_sides(df)
    to_raw = df["to_account"]
    from_raw = df["from_account"]
    ts_col = df["ts"].to_numpy("datetime64[ns]")
    ts = np.concatenate([ts_col, ts_col])

    # Count-based burst features group by account only (currency-independent).
    acct_cnt = np.concatenate([to_raw.to_numpy(), from_raw.to_numpy()])
    in_cnt = np.concatenate([np.ones(n), np.zeros(n)])
    out_cnt = np.concatenate([np.zeros(n), np.ones(n)])
    is_in = np.concatenate([np.ones(n, bool), np.zeros(n, bool)])
    orig = np.concatenate([np.arange(n), np.arange(n)])

    order_c = np.lexsort((ts, acct_cnt))
    acct_cs, ts_cs, is_in_cs, orig_cs = (
        acct_cnt[order_c], ts[order_c], is_in[order_c], orig[order_c]
    )
    in_cnt_s, out_cnt_s = in_cnt[order_c], out_cnt[order_c]

    win_in_cnt = np.zeros(2 * n)
    win_out_cnt = np.zeros(2 * n)
    bounds_c = np.flatnonzero(np.r_[True, acct_cs[1:] != acct_cs[:-1], True])
    for gi in range(len(bounds_c) - 1):
        a, b = bounds_c[gi], bounds_c[gi + 1]
        gts = ts_cs[a:b]
        left_strict = np.searchsorted(gts, gts, side="left")
        left_win = np.searchsorted(gts, gts - w, side="left")
        pic = np.r_[0.0, np.cumsum(in_cnt_s[a:b])]
        poc = np.r_[0.0, np.cumsum(out_cnt_s[a:b])]
        win_in_cnt[a:b] = pic[left_strict] - pic[left_win]
        win_out_cnt[a:b] = poc[left_strict] - poc[left_win]

    # Monetary flows credit receiver in receiving_currency and debit sender in payment_currency.
    to_amt_key = _key_with_currency(to_raw, in_cur)
    from_amt_key = _key_with_currency(from_raw, out_cur)
    acct_amt = np.concatenate([to_amt_key.to_numpy(), from_amt_key.to_numpy()])
    inflow = np.concatenate([in_amt, np.zeros(n)])
    outflow = np.concatenate([np.zeros(n), out_amt])

    order_m = np.lexsort((ts, acct_amt))
    acct_ms, ts_ms, is_in_ms, orig_ms = (
        acct_amt[order_m], ts[order_m], is_in[order_m], orig[order_m]
    )
    inflow_s, outflow_s = inflow[order_m], outflow[order_m]

    cum_in = np.zeros(2 * n)
    cum_out = np.zeros(2 * n)
    win_in_amt = np.zeros(2 * n)
    bounds_m = np.flatnonzero(np.r_[True, acct_ms[1:] != acct_ms[:-1], True])
    for gi in range(len(bounds_m) - 1):
        a, b = bounds_m[gi], bounds_m[gi + 1]
        gts = ts_ms[a:b]
        left_strict = np.searchsorted(gts, gts, side="left")
        left_win = np.searchsorted(gts, gts - w, side="left")
        pin = np.r_[0.0, np.cumsum(inflow_s[a:b])]
        pout = np.r_[0.0, np.cumsum(outflow_s[a:b])]
        cum_in[a:b] = pin[left_strict]
        cum_out[a:b] = pout[left_strict]
        win_in_amt[a:b] = pin[left_strict] - pin[left_win]

    def gather(arr: np.ndarray, is_in_arr: np.ndarray, orig_arr: np.ndarray, want_in: bool):
        out = np.zeros(n)
        mask = is_in_arr if want_in else ~is_in_arr
        out[orig_arr[mask]] = arr[mask]
        return out

    return {
        "dst_cum_in": gather(cum_in, is_in_ms, orig_ms, True),
        "dst_cum_out": gather(cum_out, is_in_ms, orig_ms, True),
        "dst_in_burst": gather(win_in_cnt, is_in_cs, orig_cs, True),
        "src_out_burst": gather(win_out_cnt, is_in_cs, orig_cs, False),
        "src_recent_in": gather(win_in_amt, is_in_ms, orig_ms, False),
    }


def _max_burst(df: pd.DataFrame, key_col: str, window: str) -> pd.Series:
    """Per-account max number of events in any trailing window (inclusive).

    Retrospective, for the investigation view: the peak inflow or outflow burst an
    account ever showed, which is what separates a fan-in collector from a legit
    account of the same total degree.
    """
    w = pd.Timedelta(window)
    out: dict[str, int] = {}
    for key, sub in df[[key_col, "ts"]].sort_values([key_col, "ts"]).groupby(key_col, sort=False):
        gts = sub["ts"].to_numpy("datetime64[ns]")
        pos = np.arange(len(gts))
        left = np.searchsorted(gts, gts - w, side="left")
        out[key] = int((pos - left + 1).max())
    return pd.Series(out)


def prior_features(df: pd.DataFrame, window: str = "3D"):
    """Return (df_with_features, feature_cols): leakage-safe streaming features.

    All historical aggregates use strictly earlier timestamps (prior_ts < ts), so
    simultaneous transactions never leak into one another regardless of row order.
    When `payment_currency` is present, monetary features (`*_amt_*`, pass-through,
    amount spike, recent inflow ratio) are scoped per (account, currency) so
    incompatible currencies are never combined.
    """
    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    src, dst = df["from_account"], df["to_account"]
    ts = df["ts"].to_numpy("datetime64[ns]")
    out_cur, in_cur, out_amt, in_amt = _flow_sides(df)

    # Counts stay account-level; monetary sums/means are scoped by leg currency when known.
    src_out_cnt, _ = _prior_count_and_sum(src, ts)
    dst_in_cnt, _ = _prior_count_and_sum(dst, ts)
    _, src_amt_out = _prior_count_and_sum(_key_with_currency(src, out_cur), ts, out_amt)
    dst_in_cnt_cur, dst_amt_in = _prior_count_and_sum(_key_with_currency(dst, in_cur), ts, in_amt)
    f = _prior_flows(df, window=window)

    feats = {
        "amount_log": np.log1p(out_amt),
        "src_out_cnt_prior": src_out_cnt,
        "src_out_deg_prior": _prior_distinct(src, dst, ts),
        "src_amt_out_prior": src_amt_out,
        "dst_in_cnt_prior": dst_in_cnt,
        "dst_in_deg_prior": _prior_distinct(dst, src, ts),
        "dst_amt_in_prior": dst_amt_in,
        "dst_amt_out_prior": f["dst_cum_out"],
        # pass-through: money the receiver has already forwarded per unit received.
        "dst_passthrough_prior": f["dst_cum_out"] / (f["dst_cum_in"] + 1.0),
        # is this received amount a spike versus what the receiver usually takes in (same currency)?
        "amt_to_dst_mean_prior": in_amt / (dst_amt_in / np.maximum(dst_in_cnt_cur, 1) + 1.0),
        # burst: transfer events arriving in a short trailing window [ts - w, ts).
        "dst_in_burst": f["dst_in_burst"],
        "src_out_burst": f["src_out_burst"],
        # u-turn: same-currency money that arrived strictly earlier and is now leaving.
        "src_recent_in_ratio": f["src_recent_in"] / (out_amt + 1.0),
        "hour": df["ts"].dt.hour.to_numpy(),
    }
    feat_df = pd.DataFrame(feats, index=df.index).fillna(0.0)
    out = pd.concat([df, feat_df], axis=1)
    return out, list(feat_df.columns)


def account_amounts_by_currency(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-account inflow, outflow, and net flow separately by currency."""
    out_cur, in_cur, out_amt, in_amt = _flow_sides(df)
    in_cur_vals = in_cur.to_numpy() if in_cur is not None else np.full(len(df), "UNSPECIFIED")
    out_cur_vals = out_cur.to_numpy() if out_cur is not None else np.full(len(df), "UNSPECIFIED")
    in_df = pd.DataFrame({
        "account": df["to_account"].to_numpy(),
        "currency": in_cur_vals,
        "amt_in": in_amt,
        "amt_out": 0.0,
        "txn_cnt": 1,
    })
    out_df = pd.DataFrame({
        "account": df["from_account"].to_numpy(),
        "currency": out_cur_vals,
        "amt_in": 0.0,
        "amt_out": out_amt,
        "txn_cnt": 1,
    })
    grouped = (
        pd.concat([in_df, out_df], ignore_index=True)
        .groupby(["account", "currency"], as_index=False)
        .sum()
    )
    grouped["net_flow"] = grouped["amt_in"] - grouped["amt_out"]
    return grouped.sort_values(["account", "currency"]).reset_index(drop=True)


def account_summary(df: pd.DataFrame, window: str = "3D") -> pd.DataFrame:
    """Retrospective per-account structure over the window (investigation + eval).

    When `payment_currency` is present and an account transacts in more than one
    currency, scalar `amt_in`, `amt_out`, `net_flow`, and `passthrough` are set to
    NaN rather than silently summing incompatible currencies. Use
    `account_amounts_by_currency(df)` for exact per-currency totals.
    """
    out_g = df.groupby("from_account")
    in_g = df.groupby("to_account")
    accts = pd.Index(sorted(set(df["from_account"]) | set(df["to_account"])), name="account")

    s = pd.DataFrame(index=accts)
    s["out_cnt"] = out_g.size().reindex(accts).fillna(0)
    s["in_cnt"] = in_g.size().reindex(accts).fillna(0)
    s["distinct_out"] = out_g["to_account"].nunique().reindex(accts).fillna(0)
    s["distinct_in"] = in_g["from_account"].nunique().reindex(accts).fillna(0)
    s["max_in_burst"] = _max_burst(df, "to_account", window).reindex(accts).fillna(0)
    s["max_out_burst"] = _max_burst(df, "from_account", window).reindex(accts).fillna(0)

    cur = _currency_series(df)
    if cur is not None:
        by_cur = account_amounts_by_currency(df)
        n_cur = by_cur.groupby("account")["currency"].nunique().reindex(accts).fillna(0).astype(int)
        first_cur = by_cur.groupby("account")["currency"].first().reindex(accts).fillna("NONE")
        is_mixed = n_cur > 1
        s["currency_count"] = n_cur
        s["primary_currency"] = np.where(is_mixed, "MIXED", first_cur)
        s["is_mixed_currency"] = is_mixed.astype(int)
        # Only populate scalar monetary totals when all activity shares one currency.
        single_totals = by_cur.groupby("account")[["amt_in", "amt_out"]].sum().reindex(accts)
        s["amt_in"] = single_totals["amt_in"].fillna(0.0).where(~is_mixed, np.nan)
        s["amt_out"] = single_totals["amt_out"].fillna(0.0).where(~is_mixed, np.nan)
    else:
        s["currency_count"] = 0
        s["primary_currency"] = "UNSPECIFIED"
        s["is_mixed_currency"] = 0
        s["amt_out"] = out_g["amount"].sum().reindex(accts).fillna(0.0)
        s["amt_in"] = in_g["amount"].sum().reindex(accts).fillna(0.0)

    hi = np.maximum(s["amt_in"], s["amt_out"])
    mixed_mask = s["is_mixed_currency"] == 1
    pt = (np.minimum(s["amt_in"], s["amt_out"]) / hi.replace(0, np.nan)).fillna(0.0)
    s["passthrough"] = pt.where(~mixed_mask, np.nan)
    s["net_flow"] = s["amt_in"] - s["amt_out"]

    # u-turn: does an outflow closely match money that just arrived? We score the
    # amount match between this outflow and the account's recent inflow, near 1 when
    # they are similar and low when they differ. High for chain and scatter
    # intermediaries that forward what they received, low for accounts whose in and out
    # happen at unrelated times and amounts, which static balance cannot tell apart.
    flows = _prior_flows(df, window=window)
    amt = df["amount"].to_numpy(float)
    recent_in = flows["src_recent_in"]
    match = np.minimum(recent_in, amt) / np.maximum(np.maximum(recent_in, amt), 1.0)
    rp = pd.Series(match, index=df["from_account"].to_numpy()).groupby(level=0).max()
    s["rapid_passthrough"] = rp.reindex(accts).fillna(0.0)

    laund = pd.concat([
        df[["from_account", "is_laundering"]].rename(columns={"from_account": "account"}),
        df[["to_account", "is_laundering"]].rename(columns={"to_account": "account"}),
    ])
    s["laundering_txns"] = laund.groupby("account")["is_laundering"].sum().reindex(accts).fillna(0)
    s["is_laundering_acct"] = (s["laundering_txns"] > 0).astype(int)
    return s.reset_index()


def structural_flags(df: pd.DataFrame, fan_pct: float = 98.0,
                     min_rapid: float = 0.85) -> pd.DataFrame:
    """Flag accounts by typology-specific structure, since no single rule fits all.

    A collector shows fan-in (many distinct senders), a distributor shows fan-out
    (many distinct receivers), a layering or scatter-gather intermediary shows
    balanced pass-through. We take a union of these, using high percentiles for the
    hub-like counts. This is first-pass triage; legit hubs still slip through, which
    is what the supervised model is for.
    """
    s = account_summary(df)
    bin_, bout = s["max_in_burst"].to_numpy(float), s["max_out_burst"].to_numpy(float)
    # burst peaks, not total degree: a collector and a legit account can have the same
    # number of counterparties, but the collector packs them into a short window.
    in_hi = np.percentile(bin_[bin_ > 0], fan_pct) if (bin_ > 0).any() else np.inf
    out_hi = np.percentile(bout[bout > 0], fan_pct) if (bout > 0).any() else np.inf
    s["fan_in_flag"] = ((bin_ >= in_hi) & (bin_ >= 4)).astype(int)
    s["fan_out_flag"] = ((bout >= out_hi) & (bout >= 4)).astype(int)
    s["passthrough_flag"] = (s["rapid_passthrough"] >= min_rapid).astype(int)
    s["flagged"] = ((s["fan_in_flag"] + s["fan_out_flag"] + s["passthrough_flag"]) > 0).astype(int)
    return s


def candidate_networks(df: pd.DataFrame, fan_pct: float = 98.0,
                       min_rapid: float = 0.85) -> pd.DataFrame:
    """Surface candidate mule networks as components of the flagged subgraph.

    The raw graph is one giant component, so we keep transfers where either endpoint
    is structurally flagged and take weakly connected components of that subgraph.
    Returns one row per component with size and, for evaluation, its share of
    laundering.
    """
    s = structural_flags(df, fan_pct=fan_pct, min_rapid=min_rapid)
    flagged = set(s.loc[s["flagged"] == 1, "account"])
    hubs = set(s.loc[(s["fan_in_flag"] == 1) | (s["fan_out_flag"] == 1), "account"])

    # Two kinds of ring. Wired typologies (chains, cycles, scatter-gather) show up as
    # transfers where both endpoints are flagged. Star typologies (fan-in, fan-out)
    # have a detectable hub and many one-shot counterparties that are invisible alone,
    # so we pull in the hub's ego network to recover the whole ring.
    both = df["from_account"].isin(flagged) & df["to_account"].isin(flagged)
    hub_edge = df["from_account"].isin(hubs) | df["to_account"].isin(hubs)
    sub = df[both | hub_edge]
    g = nx.from_pandas_edgelist(sub, "from_account", "to_account",
                                create_using=nx.DiGraph())
    comps = list(nx.weakly_connected_components(g))

    laund_acct = set(s.loc[s["is_laundering_acct"] == 1, "account"])
    recs = []
    for i, c in enumerate(sorted(comps, key=len, reverse=True)):
        recs.append({
            "network_id": i,
            "accounts": len(c),
            "flagged_accounts": len(c & flagged),
            "laundering_accounts": len(c & laund_acct),
            "laundering_share": len(c & laund_acct) / len(c),
        })
    return pd.DataFrame(recs)
