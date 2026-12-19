"""IBM-AML data: a real CSV loader and a schema-faithful mock.

The mock lets the whole pipeline run with no download. It injects the laundering
typologies the real generator uses (fan-in, fan-out, layering chains, cycles, and
scatter-gather), so structure is real work rather than a giveaway, and it mixes
legitimate traffic onto the same accounts so structure alone does not perfectly
separate mules.

The real loader reads the Kaggle files (e.g. HI-Small_Trans.csv) and normalises the
columns to the same names the rest of the code uses.
"""

from __future__ import annotations

import csv
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

REF_DATE = pd.Timestamp("2022-09-01 00:00:00")
CURRENCIES = np.array(["US Dollar", "Euro", "Yuan", "Yen", "UK Pound"])
FORMATS = np.array(["ACH", "Cheque", "Wire", "Credit Card", "Cash"])

# Columns as they appear in the raw Kaggle CSV, in order. pandas renames the second
# "Account" header to "Account.1" on read, so we use that name here.
RAW_COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1",
            "Amount Received", "Receiving Currency", "Amount Paid",
            "Payment Currency", "Payment Format", "Is Laundering"]


def _require_non_empty_strings(series: pd.Series, name: str) -> pd.Series:
    """Validate that an identifier or categorical column has no missing/blank entries."""
    if series.isna().any():
        raise ValueError(f"Missing values found in required column '{name}'.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any() or cleaned.str.lower().isin({"nan", "none"}).any():
        raise ValueError(f"Blank or invalid string values found in required column '{name}'.")
    return cleaned


def _format_bank_code(raw: str) -> str:
    """Normalise numeric bank codes by stripping leading zeros consistently."""
    value = raw.strip()
    if not value:
        raise ValueError("Empty bank identifier encountered.")
    if value.isdigit():
        return str(int(value))
    # Normalise float-formatted whole bank codes like "12.0" from upstream numeric coercion.
    if re.fullmatch(r"\d+\.0+", value):
        return str(int(float(value)))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid bank identifier: {raw!r}.")
    return value


def _amount_match_key(value: float | str) -> str:
    """Exact normalized decimal string for joining pattern annotations without rounding."""
    try:
        dec = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid amount value for pattern key: {value!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite amount value for pattern key: {value!r}.")
    if dec == 0:
        return "0"
    return f"{dec.normalize():f}"


def _require_valid_amounts(series: pd.Series, name: str) -> pd.Series:
    """Validate amounts are numeric, finite, and non-negative."""
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ValueError(f"Missing or non-numeric values found in '{name}'.")
    arr = values.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in '{name}'.")
    if (arr < 0).any():
        raise ValueError(f"Negative values found in '{name}'.")
    return values.astype(float)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and map raw IBM-AML columns to the names the pipeline uses.

    Account ids are only unique together with their bank, so the account key is
    bank-prefixed via a single canonical normaliser. Repeated legitimate transfers
    are preserved; exact source-row duplicates are not silently dropped.
    """
    missing = [col for col in RAW_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required IBM-AML columns: {missing}.")

    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    if ts.isna().any():
        raise ValueError("Missing or unparseable values found in 'Timestamp'.")

    from_bank = _require_non_empty_strings(df["From Bank"], "From Bank").map(_format_bank_code)
    to_bank = _require_non_empty_strings(df["To Bank"], "To Bank").map(_format_bank_code)
    from_acct_id = _require_non_empty_strings(df["Account"], "Account")
    to_acct_id = _require_non_empty_strings(df["Account.1"], "Account.1")
    amount_paid = _require_valid_amounts(df["Amount Paid"], "Amount Paid")
    amount_received = _require_valid_amounts(df["Amount Received"], "Amount Received")
    pay_cur = _require_non_empty_strings(df["Payment Currency"], "Payment Currency")
    rec_cur = _require_non_empty_strings(df["Receiving Currency"], "Receiving Currency")
    pay_fmt = _require_non_empty_strings(df["Payment Format"], "Payment Format")

    label = pd.to_numeric(df["Is Laundering"], errors="coerce")
    if label.isna().any() or not label.isin([0, 1]).all():
        raise ValueError("Column 'Is Laundering' must contain only 0 or 1 with no missing values.")

    out = pd.DataFrame({
        "ts": ts,
        "from_bank": from_bank,
        "from_account": from_bank + "-" + from_acct_id,
        "to_bank": to_bank,
        "to_account": to_bank + "-" + to_acct_id,
        "amount_paid": amount_paid,
        "amount_received": amount_received,
        "payment_currency": pay_cur,
        "receiving_currency": rec_cur,
        "payment_format": pay_fmt,
        "is_laundering": label.astype(int),
    })
    out["amount"] = out["amount_paid"]
    if "Pattern" in df.columns:
        out["pattern"] = df["Pattern"].fillna("").astype(str)
    return out.sort_values("ts", kind="mergesort").reset_index(drop=True)


def load_aml(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Load a real IBM-AML transactions CSV (e.g. HI-Small_Trans.csv)."""
    str_cols = {
        "From Bank": str,
        "Account": str,
        "To Bank": str,
        "Account.1": str,
        "Receiving Currency": str,
        "Payment Currency": str,
        "Payment Format": str,
    }
    return _normalise(pd.read_csv(path, nrows=nrows, dtype=str_cols, keep_default_na=True))


def load_aml_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an in-memory raw frame (used by the mock and tests)."""
    return _normalise(df)


# --------------------------------------------------------------------------- mock

def _accounts(rng, bank_pool, n):
    banks = rng.choice(bank_pool, n)
    ids = rng.integers(0x10000000, 0x9FFFFFFF, n)
    return np.array([f"{b:03d}-{i:08X}" for b, i in zip(banks, ids, strict=False)])


def mock_aml_frames(n_accounts: int = 6000, n_legit: int = 60_000, n_fan_in: int = 40,
                    n_fan_out: int = 40, n_chains: int = 40, n_cycles: int = 30,
                    n_scatter_gather: int = 25, seed: int = 7) -> pd.DataFrame:
    """Build a schema-faithful mock with injected laundering typologies.

    Returns a raw frame with the same columns as the Kaggle CSV plus a `Pattern`
    column (empty for legitimate rows) that the real files carry separately and that
    the evaluation uses for per-typology breakdowns.
    """
    rng = np.random.default_rng(seed)
    window_s = 45 * 86_400
    bank_pool = np.arange(1, 60)
    legit_accounts = _accounts(rng, bank_pool, n_accounts)
    mule_pool = _accounts(rng, bank_pool, 6000)
    rows = []

    def add(src, dst, t, amt, laundering, pattern=""):
        cur = rng.choice(CURRENCIES)
        sb, sa = src.split("-")
        db, da = dst.split("-")
        rows.append((REF_DATE + pd.Timedelta(seconds=float(t)), sb, sa, db, da,
                     round(float(amt), 2), cur, round(float(amt), 2), cur,
                     rng.choice(FORMATS), int(laundering), pattern))

    # --- legitimate background traffic (also lands on mule accounts by chance) ---
    src_idx = rng.integers(0, n_accounts, n_legit)
    dst_idx = rng.integers(0, n_accounts, n_legit)
    t_legit = rng.uniform(0, window_s, n_legit)
    amt_legit = np.maximum(1.0, rng.lognormal(6.0, 1.1, n_legit))
    for s, d, t, a in zip(src_idx, dst_idx, t_legit, amt_legit, strict=False):
        if s != d:
            add(legit_accounts[s], legit_accounts[d], t, a, 0)

    mp = 0

    def take(k):
        nonlocal mp
        got = mule_pool[mp:mp + k]
        mp += k
        return got

    # give mule accounts a little legitimate traffic too, so structure is not a tell
    def legit_noise(members, per=1):
        for m in members:
            for _ in range(per):
                other = legit_accounts[rng.integers(0, n_accounts)]
                add(m, other, rng.uniform(0, window_s),
                    max(1.0, rng.lognormal(5.5, 1.0)), 0)

    # --- fan-in (gather): many sources -> one collector, short window ---
    for _ in range(n_fan_in):
        m = take(int(rng.integers(6, 16)) + 1)
        collector = m[0]
        t0, base = rng.uniform(0, window_s - 3 * 86_400), rng.uniform(2000, 20000)
        for s in m[1:]:
            add(s, collector, t0 + rng.uniform(0, 2 * 86_400),
                base * rng.uniform(0.8, 1.2), 1, "fan_in")
        legit_noise(m)

    # --- fan-out (scatter): one distributor -> many ---
    for _ in range(n_fan_out):
        m = take(int(rng.integers(6, 16)) + 1)
        distributor = m[0]
        t0, base = rng.uniform(0, window_s - 3 * 86_400), rng.uniform(2000, 20000)
        for d in m[1:]:
            add(distributor, d, t0 + rng.uniform(0, 2 * 86_400),
                base * rng.uniform(0.8, 1.2), 1, "fan_out")
        legit_noise(m)

    # --- layering chain: A -> B -> C -> ... pass-through, increasing time ---
    for _ in range(n_chains):
        m = take(int(rng.integers(4, 8)))
        t, amt = rng.uniform(0, window_s - 5 * 86_400), rng.uniform(5000, 40000)
        for i in range(len(m) - 1):
            t += rng.uniform(3600, 2 * 86_400)
            add(m[i], m[i + 1], t, amt * rng.uniform(0.9, 0.99), 1, "chain")
        legit_noise(m)

    # --- cycle: A -> B -> C -> A ---
    for _ in range(n_cycles):
        m = take(int(rng.integers(3, 6)))
        t, amt = rng.uniform(0, window_s - 5 * 86_400), rng.uniform(5000, 30000)
        for i in range(len(m)):
            t += rng.uniform(3600, 2 * 86_400)
            add(m[i], m[(i + 1) % len(m)], t, amt * rng.uniform(0.9, 0.99), 1, "cycle")
        legit_noise(m)

    # --- scatter-gather: source -> many intermediaries -> collector ---
    for _ in range(n_scatter_gather):
        m = take(int(rng.integers(5, 10)) + 2)
        source, collector, mids = m[0], m[1], m[2:]
        t0 = rng.uniform(0, window_s - 4 * 86_400)
        amt, k = rng.uniform(8000, 50000), len(mids)
        for mid in mids:
            add(source, mid, t0 + rng.uniform(0, 86_400),
                amt / k * rng.uniform(0.9, 1.1), 1, "scatter_gather")
            add(mid, collector, t0 + rng.uniform(86_400, 2 * 86_400),
                amt / k * rng.uniform(0.85, 1.0), 1, "scatter_gather")
        legit_noise(m)

    raw = pd.DataFrame(rows, columns=RAW_COLS + ["Pattern"])
    return raw.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)


def write_mock_aml(out_dir: str | Path, **kwargs) -> Path:
    """Write a mock CSV shaped like HI-Small_Trans.csv (drops the Pattern column)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "mock_Trans.csv"
    mock_aml_frames(**kwargs).drop(columns=["Pattern"]).to_csv(path, index=False)
    return path


# Synthetic test-fixture conversion factors ONLY (NOT real-world market FX rates).
_SYNTHETIC_FX_FIXTURE_FACTORS: dict[str, float] = {
    "US Dollar": 1.0,
    "Euro": 0.9,
    "UK Pound": 0.8,
    "Yuan": 7.0,
    "Yen": 140.0,
}


def realistic_mock_aml_frames(
    n_accounts: int = 3000,
    n_legit: int = 30_000,
    n_legit_hubs: int = 12,
    n_legit_dormant: int = 40,
    n_fan_in: int = 20,
    n_fan_out: int = 20,
    n_chains: int = 20,
    n_cycles: int = 15,
    n_scatter_gather: int = 15,
    n_gather_scatter: int = 12,
    n_bipartite: int = 12,
    n_dormant_mules: int = 15,
    cross_currency_prob: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Opt-in realistic synthetic AML frame for Phase 2+ behavioural evaluation.

    Unlike `mock_aml_frames()` (which stays untouched for baseline regression tests),
    this generator adds:
      - steady legitimate high-volume hubs (payroll/merchants/processors)
      - legitimate dormant-then-active accounts alongside dormant-reactivated mules
      - cross-currency transfers using synthetic fixture multipliers (NOT market FX)
      - minute-resolution timestamps producing realistic simultaneous ties
      - heavier, variable legitimate noise on mule accounts (2..8 transfers)
      - additional IBM-AML typologies (`gather_scatter`, `bipartite`)

    Synthetic evaluation ONLY: results here must never be reported as real-world
    detection performance.
    """
    rng = np.random.default_rng(seed)
    window_s = 45 * 86_400
    bank_pool = np.arange(1, 60)
    legit_accounts = _accounts(rng, bank_pool, n_accounts)
    hub_accounts = _accounts(rng, bank_pool, n_legit_hubs)
    dormant_legit = _accounts(rng, bank_pool, n_legit_dormant)
    mule_pool = _accounts(rng, bank_pool, 5000)
    rows = []

    def floor_minute(t_sec: float) -> pd.Timestamp:
        whole_min = int(max(0.0, t_sec) // 60)
        return REF_DATE + pd.Timedelta(minutes=whole_min)

    def add(src, dst, t_sec, amt_paid, laundering, pattern="", allow_fx=True):
        pay_cur = str(rng.choice(CURRENCIES))
        if allow_fx and rng.random() < cross_currency_prob:
            rec_cur = str(rng.choice([c for c in CURRENCIES if c != pay_cur]))
            # Synthetic test-fixture ratio only (NOT market FX rate).
            ratio = _SYNTHETIC_FX_FIXTURE_FACTORS[rec_cur] / _SYNTHETIC_FX_FIXTURE_FACTORS[pay_cur]
            amt_rec = amt_paid * ratio * rng.uniform(0.98, 1.02)
        else:
            rec_cur = pay_cur
            amt_rec = amt_paid
        sb, sa = src.split("-")
        db, da = dst.split("-")
        rows.append((
            floor_minute(t_sec), sb, sa, db, da,
            round(float(amt_rec), 2), rec_cur, round(float(amt_paid), 2), pay_cur,
            str(rng.choice(FORMATS)), int(laundering), pattern,
        ))

    # --- ordinary legitimate background traffic with repeated counterparties ---
    src_idx = rng.integers(0, n_accounts, n_legit)
    dst_idx = rng.integers(0, n_accounts, n_legit)
    t_legit = rng.uniform(0, window_s, n_legit)
    # Wide lognormal tail overlaps laundering amounts so amount_log alone cannot cheat.
    amt_legit = np.maximum(5.0, rng.lognormal(6.5, 1.3, n_legit))
    for s, d, t, a in zip(src_idx, dst_idx, t_legit, amt_legit, strict=False):
        if s != d:
            add(legit_accounts[s], legit_accounts[d], t, a, 0)

    # --- steady legitimate high-volume hubs (merchants / processors / payroll) ---
    for hub in hub_accounts:
        n_tx = int(rng.integers(180, 320))
        counterparties = rng.choice(legit_accounts, size=int(rng.integers(25, 80)), replace=False)
        ts_hub = rng.uniform(0, window_s, n_tx)
        base_amt = rng.uniform(250.0, 8000.0)
        for t in ts_hub:
            cp = counterparties[int(rng.integers(0, len(counterparties)))]
            amt = base_amt * rng.uniform(0.4, 2.0)
            if rng.random() < 0.5:
                add(hub, cp, t, amt, 0)
            else:
                add(cp, hub, t, amt, 0)

    # --- legitimate dormant-then-active accounts (inactive 18..28 days -> 1..2 normal txns) ---
    for acct in dormant_legit:
        early_t = rng.uniform(0, 8 * 86_400)
        gap = rng.uniform(18 * 86_400, 28 * 86_400)
        other1 = legit_accounts[int(rng.integers(0, n_accounts))]
        add(acct, other1, early_t, max(20.0, rng.lognormal(5.5, 0.8)), 0)
        n_after = int(rng.integers(1, 3))
        for _ in range(n_after):
            other = legit_accounts[int(rng.integers(0, n_accounts))]
            add(acct, other, min(window_s - 60, early_t + gap + rng.uniform(0, 86_400)),
                max(20.0, rng.lognormal(5.6, 0.8)), 0)

    mp = 0

    def take(k: int):
        nonlocal mp
        got = mule_pool[mp:mp + k]
        mp += k
        return got

    # Variable legitimate noise on mule accounts so total degree is not a trivial tell.
    def legit_noise(members):
        for m in members:
            for _ in range(int(rng.integers(2, 9))):
                other = legit_accounts[int(rng.integers(0, n_accounts))]
                t = rng.uniform(0, window_s)
                amt = max(10.0, rng.lognormal(5.6, 1.0))
                if rng.random() < 0.5:
                    add(m, other, t, amt, 0)
                else:
                    add(other, m, t, amt, 0)

    # --- fan-in ---
    for _ in range(n_fan_in):
        m = take(int(rng.integers(6, 15)) + 1)
        collector, t0, base = m[0], rng.uniform(0, window_s - 3 * 86_400), rng.uniform(400, 12000)
        for s in m[1:]:
            add(s, collector, t0 + rng.uniform(0, 2 * 86_400),
                base * rng.uniform(0.8, 1.2), 1, "fan_in")
        legit_noise(m)

    # --- fan-out ---
    for _ in range(n_fan_out):
        m = take(int(rng.integers(6, 15)) + 1)
        dist, t0, base = m[0], rng.uniform(0, window_s - 3 * 86_400), rng.uniform(400, 12000)
        for d in m[1:]:
            add(dist, d, t0 + rng.uniform(0, 2 * 86_400),
                base * rng.uniform(0.8, 1.2), 1, "fan_out")
        legit_noise(m)

    # --- layering chain ---
    for _ in range(n_chains):
        m = take(int(rng.integers(4, 8)))
        t, amt = rng.uniform(0, window_s - 5 * 86_400), rng.uniform(600, 18000)
        for i in range(len(m) - 1):
            t += rng.uniform(1800, 2 * 86_400)
            add(m[i], m[i + 1], t, amt * rng.uniform(0.9, 0.99), 1, "chain")
        legit_noise(m)

    # --- cycle ---
    for _ in range(n_cycles):
        m = take(int(rng.integers(3, 6)))
        t, amt = rng.uniform(0, window_s - 5 * 86_400), rng.uniform(600, 15000)
        for i in range(len(m)):
            t += rng.uniform(1800, 2 * 86_400)
            add(m[i], m[(i + 1) % len(m)], t, amt * rng.uniform(0.9, 0.99), 1, "cycle")
        legit_noise(m)

    # --- scatter-gather ---
    for _ in range(n_scatter_gather):
        m = take(int(rng.integers(5, 9)) + 2)
        source, collector, mids = m[0], m[1], m[2:]
        t0, amt = rng.uniform(0, window_s - 4 * 86_400), rng.uniform(1500, 22000)
        k = len(mids)
        for mid in mids:
            add(source, mid, t0 + rng.uniform(0, 86_400),
                amt / k * rng.uniform(0.9, 1.1), 1, "scatter_gather")
            add(mid, collector, t0 + rng.uniform(86_400, 2 * 86_400),
                amt / k * rng.uniform(0.85, 1.0), 1, "scatter_gather")
        legit_noise(m)

    # --- gather-scatter ---
    for _ in range(n_gather_scatter):
        n_in = int(rng.integers(4, 7))
        n_out = int(rng.integers(4, 7))
        m = take(1 + n_in + n_out)
        hub, sources, dests = m[0], m[1:1 + n_in], m[1 + n_in:]
        t0, amt = rng.uniform(0, window_s - 4 * 86_400), rng.uniform(1500, 20000)
        for s in sources:
            add(s, hub, t0 + rng.uniform(0, 86_400),
                amt / n_in * rng.uniform(0.9, 1.1), 1, "gather_scatter")
        for d in dests:
            add(hub, d, t0 + rng.uniform(86_400, 2 * 86_400),
                amt / n_out * rng.uniform(0.85, 1.0), 1, "gather_scatter")
        legit_noise(m)

    # --- bipartite ---
    for _ in range(n_bipartite):
        n_left = int(rng.integers(3, 5))
        n_right = int(rng.integers(3, 5))
        m = take(n_left + n_right)
        left, right = m[:n_left], m[n_left:]
        t0, base = rng.uniform(0, window_s - 3 * 86_400), rng.uniform(400, 9000)
        for src in left:
            for dst in right:
                if rng.random() < 0.75:
                    add(src, dst, t0 + rng.uniform(0, 2 * 86_400),
                        base * rng.uniform(0.85, 1.15), 1, "bipartite")
        legit_noise(m)

    # --- dormant-then-reactivated mules (inactive 18..28 days -> fan-out or fan-in) ---
    for idx in range(n_dormant_mules):
        m = take(int(rng.integers(5, 9)) + 1)
        mule = m[0]
        early_t = rng.uniform(0, 6 * 86_400)
        gap = rng.uniform(18 * 86_400, 28 * 86_400)
        for _ in range(int(rng.integers(1, 3))):
            other = legit_accounts[int(rng.integers(0, n_accounts))]
            add(mule, other, max(0.0, early_t - rng.uniform(0, 3600)),
                max(30.0, rng.lognormal(6.2, 0.9)), 0)
        burst_t = min(window_s - 2 * 86_400, early_t + gap)
        base = rng.uniform(500, 12000)
        if idx % 2 == 0:
            for d in m[1:]:
                add(mule, d, burst_t + rng.uniform(0, 12 * 3600),
                    base * rng.uniform(0.8, 1.2), 1, "fan_out")
        else:
            for s in m[1:]:
                add(s, mule, burst_t + rng.uniform(0, 12 * 3600),
                    base * rng.uniform(0.8, 1.2), 1, "fan_in")

    raw = pd.DataFrame(rows, columns=RAW_COLS + ["Pattern"])
    return raw.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------------- patterns file

def _bank_account(bank: str, account: str) -> str:
    """Canonical bank-prefixed account key shared with `_normalise`."""
    acct = account.strip()
    if not acct:
        raise ValueError("Empty account identifier encountered.")
    return f"{_format_bank_code(bank)}-{acct}"


def load_patterns(path: str | Path) -> pd.DataFrame:
    """Parse HI-Small_Patterns.txt into labelled laundering transfers.

    The file is blocks delimited by `BEGIN LAUNDERING ATTEMPT - <TYPOLOGY>` and
    `END LAUNDERING ATTEMPT`, with transaction rows in the raw Trans format.
    Amounts keep full precision (no 2-decimal rounding) and payment currency is
    preserved so pattern joins avoid precision or cross-currency collisions.
    """
    typ = None
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for p in reader:
            if not p:
                continue
            line = ",".join(p)
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                m = re.search(r"ATTEMPT\s*-\s*([^:]+)", line)
                if m:
                    raw_typ = m.group(1).strip().lower()
                    typ = re.sub(r"[\s-]+", "_", raw_typ)
                else:
                    typ = "unknown"
            elif line.startswith("END LAUNDERING ATTEMPT"):
                typ = None
            elif typ and len(p) >= 11:
                ts = pd.to_datetime(p[0], errors="coerce")
                if pd.isna(ts):
                    raise ValueError(f"Unparseable timestamp in patterns file: {p[0]!r}.")
                amt_raw = p[7].strip()
                amt_key = _amount_match_key(amt_raw)
                amt_val = float(amt_raw)
                if not np.isfinite(amt_val) or amt_val < 0:
                    raise ValueError(f"Invalid amount in patterns file: {p[7]!r}.")
                rows.append((
                    ts,
                    _bank_account(p[1], p[2]),
                    _bank_account(p[3], p[4]),
                    amt_val,
                    p[8].strip(),
                    amt_key,
                    typ,
                ))
    return pd.DataFrame(
        rows,
        columns=[
            "ts", "from_account", "to_account", "amount",
            "payment_currency", "amount_key", "pattern",
        ],
    )


def attach_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Add `pattern` and `pattern_conflict` columns by joining pattern annotations.

    Uses exact normalized decimal amount matching (without altering financial
    `amount` values) and matches `payment_currency` when present in both frames.
    Exact duplicate `(key, pattern)` annotations are collapsed cleanly; when one
    transaction maps to multiple distinct typologies, all labels are preserved
    (sorted, pipe-delimited) and `pattern_conflict` is set to `True`.
    """
    out = df.copy()
    if "pattern" in out.columns:
        raise ValueError("Column 'pattern' already exists; drop it before calling attach_patterns.")
    p = patterns.copy()
    if "amount_key" not in p.columns:
        p["amount_key"] = p["amount"].map(_amount_match_key)
    out["_amount_key"] = out["amount"].map(_amount_match_key)

    join_key = ["ts", "from_account", "to_account", "_amount_key"]
    p = p.rename(columns={"amount_key": "_amount_key"})
    key = ["ts", "from_account", "to_account", "_amount_key"]
    if "payment_currency" in out.columns and "payment_currency" in p.columns:
        join_key.append("payment_currency")
        key.append("payment_currency")

    dedup = p[key + ["pattern"]].drop_duplicates()
    grouped = (
        dedup.groupby(key, as_index=False)["pattern"]
        .agg(lambda vals: "|".join(sorted(set(vals))))
    )
    counts = dedup.groupby(key, as_index=False)["pattern"].nunique()
    counts = counts.rename(columns={"pattern": "_label_count"})
    grouped = grouped.merge(counts, on=key, how="left")

    merged = out.merge(grouped, on=join_key, how="left")
    merged["pattern"] = merged["pattern"].fillna("")
    merged["pattern_conflict"] = merged["_label_count"].fillna(0).astype(int) > 1
    return merged.drop(columns=["_amount_key", "_label_count"])
