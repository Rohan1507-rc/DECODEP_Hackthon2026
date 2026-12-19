"""DuckDB-backed data adapter for the NFPC Phase 1 banking dataset.

Unlike the IBM-AML directed transfer schema handled by `aml.aml_data`, NFPC is a
multi-table, account-centric dataset (single currency INR, `D`/`C` ledger entries,
negative reversal amounts, and bipartite `ACCT_* <-> CP_*` relationships with zero
overlap between `account_id` and `counterparty_id`).

Design rules:
- Original CSVs are never modified, deleted, or copied into the repository.
- DuckDB runs with an explicit memory cap, thread cap, and spill directory
  (defaulting to `D:\\MULEGUARD_DATA\\nfpc` when `D:\\` is available).
- Explicit column schemas prevent CSV sniffers from mis-typing sparse date columns
  such as `mule_flag_date` or `freeze_date`.
- Leaky operational/label columns (`freeze_date`, `unfreeze_date`, `account_status`,
  `mule_flag_date`, `alert_reason`, `flagged_by_branch`) are strictly quarantined
  out of all feature views and validated via `assert_no_leaky_columns()`.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DEFAULT_WORK_DIR = Path(r"D:\MULEGUARD_DATA\nfpc")
DEFAULT_MEMORY_LIMIT = "2GB"
DEFAULT_THREADS = 4
CURRENCY_MAP = {1: "INR"}

# Strictly excluded from all model features (post-outcome / operational leakage).
LEAKY_ACCOUNT_COLS: tuple[str, ...] = (
    "freeze_date",
    "unfreeze_date",
    "account_status",
)
LEAKY_LABEL_COLS: tuple[str, ...] = (
    "mule_flag_date",
    "alert_reason",
    "flagged_by_branch",
)
ALL_LEAKY_COLS: tuple[str, ...] = LEAKY_ACCOUNT_COLS + LEAKY_LABEL_COLS

TX_SCHEMA: dict[str, str] = {
    "transaction_id": "VARCHAR",
    "account_id": "VARCHAR",
    "transaction_timestamp": "TIMESTAMP",
    "mcc_code": "BIGINT",
    "channel": "VARCHAR",
    "amount": "DOUBLE",
    "txn_type": "VARCHAR",
    "counterparty_id": "VARCHAR",
}

ACCOUNTS_SCHEMA: dict[str, str] = {
    "account_id": "VARCHAR",
    "account_status": "VARCHAR",
    "product_code": "BIGINT",
    "currency_code": "BIGINT",
    "account_opening_date": "DATE",
    "branch_code": "BIGINT",
    "branch_pin": "DOUBLE",
    "avg_balance": "DOUBLE",
    "product_family": "VARCHAR",
    "nomination_flag": "VARCHAR",
    "cheque_allowed": "VARCHAR",
    "cheque_availed": "VARCHAR",
    "num_chequebooks": "BIGINT",
    "last_mobile_update_date": "DATE",
    "kyc_compliant": "VARCHAR",
    "last_kyc_date": "DATE",
    "rural_branch": "VARCHAR",
    "monthly_avg_balance": "DOUBLE",
    "quarterly_avg_balance": "DOUBLE",
    "daily_avg_balance": "DOUBLE",
    "freeze_date": "DATE",
    "unfreeze_date": "DATE",
}

CUSTOMERS_SCHEMA: dict[str, str] = {
    "customer_id": "VARCHAR",
    "date_of_birth": "DATE",
    "relationship_start_date": "DATE",
    "pan_available": "VARCHAR",
    "aadhaar_available": "VARCHAR",
    "passport_available": "VARCHAR",
    "mobile_banking_flag": "VARCHAR",
    "internet_banking_flag": "VARCHAR",
    "atm_card_flag": "VARCHAR",
    "demat_flag": "VARCHAR",
    "credit_card_flag": "VARCHAR",
    "fastag_flag": "VARCHAR",
    "customer_pin": "BIGINT",
    "permanent_pin": "BIGINT",
}

LINKAGE_SCHEMA: dict[str, str] = {
    "customer_id": "VARCHAR",
    "account_id": "VARCHAR",
}

PRODUCT_SCHEMA: dict[str, str] = {
    "customer_id": "VARCHAR",
    "loan_sum": "DOUBLE",
    "loan_count": "BIGINT",
    "cc_sum": "DOUBLE",
    "cc_count": "BIGINT",
    "od_sum": "DOUBLE",
    "od_count": "BIGINT",
    "ka_sum": "DOUBLE",
    "ka_count": "BIGINT",
    "sa_sum": "DOUBLE",
    "sa_count": "BIGINT",
}

TRAIN_LABELS_SCHEMA: dict[str, str] = {
    "account_id": "VARCHAR",
    "is_mule": "BIGINT",
    "mule_flag_date": "DATE",
    "alert_reason": "VARCHAR",
    "flagged_by_branch": "DOUBLE",
}

TEST_ACCOUNTS_SCHEMA: dict[str, str] = {
    "account_id": "VARCHAR",
}

REQUIRED_STATIC_FILES: tuple[str, ...] = (
    "accounts.csv",
    "customers.csv",
    "customer_account_linkage.csv",
    "product_details.csv",
    "train_labels.csv",
    "test_accounts.csv",
)


def _sql_quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _sql_columns(schema: dict[str, str]) -> str:
    items = ", ".join(f"'{col}': '{dtype}'" for col, dtype in schema.items())
    return "{" + items + "}"


def _sql_str_list(values: Iterable[str]) -> str:
    escaped = ["'" + str(v).replace("'", "''") + "'" for v in values]
    return ", ".join(escaped)


def assert_no_leaky_columns(columns: Iterable[str]) -> None:
    """Raise ValueError if any quarantined post-outcome/label column is present."""
    present = sorted(set(columns) & set(ALL_LEAKY_COLS))
    if present:
        raise ValueError(
            f"Leaky columns are forbidden in NFPC feature matrices: {present}."
        )


def resolve_tx_shards(raw_dir: Path, expected_shards: int | None = None) -> list[Path]:
    """Return sorted `transactions_part_*.csv` paths and verify non-empty presence."""
    shards = sorted(raw_dir.glob("transactions_part_*.csv"))
    if not shards:
        raise FileNotFoundError(
            f"No transactions_part_*.csv files found in '{raw_dir}'."
        )
    if expected_shards is not None and len(shards) != expected_shards:
        raise ValueError(
            f"Expected {expected_shards} transaction shards in '{raw_dir}', "
            f"found {len(shards)}."
        )
    return shards


def validate_nfpc_dir(raw_dir: str | Path, expected_shards: int | None = 6) -> Path:
    """Validate that required NFPC CSV tables and transaction shards exist."""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"NFPC directory does not exist: '{root}'.")
    missing = [name for name in REQUIRED_STATIC_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required NFPC files in '{root}': {missing}."
        )
    resolve_tx_shards(root, expected_shards=expected_shards)
    return root


def open_duckdb(
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    temp_directory: str | Path | None = None,
    preserve_insertion_order: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection configured for bounded laptop RAM."""
    if threads < 1:
        raise ValueError("threads must be >= 1.")
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    order_flag = "true" if preserve_insertion_order else "false"
    con.execute(f"SET preserve_insertion_order = {order_flag}")
    if temp_directory is not None:
        tmp = Path(temp_directory)
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = {_sql_quote(tmp)}")
    return con


def _create_csv_view(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    source_sql: str,
    schema: dict[str, str],
) -> None:
    con.execute(
        f"CREATE OR REPLACE VIEW {view_name} AS "
        f"SELECT * FROM read_csv({source_sql}, header=true, columns={_sql_columns(schema)}, "
        "nullstr=['', 'NA', 'NULL', 'null', 'None'])"
    )


def register_nfpc_views(
    con: duckdb.DuckDBPyConnection,
    raw_dir: str | Path,
    tx_parquet: str | Path | None = None,
    expected_shards: int | None = None,
) -> None:
    """Register strictly typed read-only views for all NFPC tables.

    Leaky account columns (`freeze_date`, `unfreeze_date`, `account_status`) and
    label metadata (`mule_flag_date`, `alert_reason`, `flagged_by_branch`) are
    excluded from `accounts_safe` and `train_targets`.
    """
    root = validate_nfpc_dir(raw_dir, expected_shards=expected_shards)
    if tx_parquet is not None:
        pq = Path(tx_parquet)
        if not pq.is_file():
            raise FileNotFoundError(f"Transaction Parquet cache not found: '{pq}'.")
        con.execute(
            f"CREATE OR REPLACE VIEW transactions AS SELECT * FROM read_parquet({_sql_quote(pq)})"
        )
    else:
        shards = resolve_tx_shards(root, expected_shards=expected_shards)
        shard_list = "[" + ", ".join(_sql_quote(p) for p in shards) + "]"
        _create_csv_view(con, "raw_transactions", shard_list, TX_SCHEMA)
        # Preserve original IDs, timestamps, direction, negative reversals, and INR currency.
        con.execute(
            """
            CREATE OR REPLACE VIEW transactions AS
            SELECT
                transaction_id,
                account_id,
                transaction_timestamp,
                mcc_code,
                channel,
                amount,
                txn_type,
                counterparty_id,
                'INR' AS currency,
                (amount < 0) AS is_reversal,
                abs(amount) AS abs_amount,
                CASE WHEN txn_type = 'C' THEN amount ELSE -amount END AS signed_amount
            FROM raw_transactions
            """
        )

    _create_csv_view(con, "raw_accounts", _sql_quote(root / "accounts.csv"), ACCOUNTS_SCHEMA)
    _create_csv_view(con, "raw_customers", _sql_quote(root / "customers.csv"), CUSTOMERS_SCHEMA)
    _create_csv_view(
        con,
        "customer_account_linkage",
        _sql_quote(root / "customer_account_linkage.csv"),
        LINKAGE_SCHEMA,
    )
    _create_csv_view(
        con, "product_details", _sql_quote(root / "product_details.csv"), PRODUCT_SCHEMA
    )
    _create_csv_view(
        con, "raw_train_labels", _sql_quote(root / "train_labels.csv"), TRAIN_LABELS_SCHEMA
    )
    _create_csv_view(
        con, "test_accounts", _sql_quote(root / "test_accounts.csv"), TEST_ACCOUNTS_SCHEMA
    )

    safe_acct_cols = [c for c in ACCOUNTS_SCHEMA if c not in LEAKY_ACCOUNT_COLS]
    con.execute(
        f"CREATE OR REPLACE VIEW accounts_safe AS "
        f"SELECT {', '.join(safe_acct_cols)} FROM raw_accounts"
    )
    con.execute("CREATE OR REPLACE VIEW customers_safe AS SELECT * FROM raw_customers")
    con.execute(
        "CREATE OR REPLACE VIEW train_targets AS "
        "SELECT account_id, is_mule FROM raw_train_labels"
    )
    con.execute(
        "CREATE OR REPLACE VIEW train_label_metadata AS "
        "SELECT account_id, is_mule, mule_flag_date, alert_reason, flagged_by_branch "
        "FROM raw_train_labels"
    )


def validate_nfpc_integrity(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Run core schema, reversal, duplicate, and bipartite-namespace integrity checks."""
    checks = {
        "tx_rows": "SELECT count(*) FROM transactions",
        "tx_invalid_txn_type": (
            "SELECT count(*) FROM transactions WHERE txn_type IS NULL OR txn_type NOT IN ('D', 'C')"
        ),
        "tx_null_keys": (
            "SELECT count(*) FROM transactions "
            "WHERE transaction_id IS NULL OR account_id IS NULL "
            "OR transaction_timestamp IS NULL OR counterparty_id IS NULL OR amount IS NULL"
        ),
        "tx_nonfinite_amount": (
            "SELECT count(*) FROM transactions WHERE isnan(amount) OR isinf(amount)"
        ),
        "tx_reversal_rows": "SELECT count(*) FROM transactions WHERE is_reversal",
        "tx_duplicate_ids": (
            "SELECT count(*) FROM ("
            "SELECT transaction_id FROM transactions GROUP BY 1 HAVING count(*) > 1)"
        ),
        "cp_account_overlap": (
            "SELECT count(DISTINCT t.counterparty_id) FROM transactions t "
            "JOIN accounts_safe a ON t.counterparty_id = a.account_id"
        ),
        "train_test_overlap": (
            "SELECT count(*) FROM train_targets tr JOIN test_accounts te USING (account_id)"
        ),
        "train_invalid_label": (
            "SELECT count(*) FROM train_targets WHERE is_mule IS NULL OR is_mule NOT IN (0, 1)"
        ),
    }
    return {name: int(con.execute(sql).fetchone()[0]) for name, sql in checks.items()}


def build_transaction_parquet(
    raw_dir: str | Path,
    out_path: str | Path,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    temp_directory: str | Path | None = None,
    expected_shards: int | None = None,
) -> Path:
    """Convert raw NFPC transaction CSV shards into a sorted ZSTD Parquet cache.

    Preserves negative reversal rows, direction (`D`/`C`), exact timestamps,
    original `account_id`/`counterparty_id` strings, and `INR` currency tag.
    Validates that `txn_type` contains only `'D'` or `'C'` and no keys are null.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    con = open_duckdb(
        memory_limit=memory_limit,
        threads=threads,
        temp_directory=temp_directory or out.parent / "duckdb_tmp",
    )
    try:
        register_nfpc_views(con, raw_dir, expected_shards=expected_shards)
        bad_dir = int(
            con.execute(
                "SELECT count(*) FROM transactions "
                "WHERE txn_type IS NULL OR txn_type NOT IN ('D', 'C')"
            ).fetchone()[0]
        )
        if bad_dir > 0:
            raise ValueError(f"Found {bad_dir} rows with invalid txn_type (expected 'D' or 'C').")
        bad_keys = int(
            con.execute(
                "SELECT count(*) FROM transactions "
                "WHERE transaction_id IS NULL OR account_id IS NULL "
                "OR transaction_timestamp IS NULL OR counterparty_id IS NULL "
                "OR amount IS NULL OR isnan(amount) OR isinf(amount)"
            ).fetchone()[0]
        )
        if bad_keys > 0:
            raise ValueError(f"Found {bad_keys} rows with null keys or non-finite amounts.")

        con.execute(
            f"""
            COPY (
                SELECT
                    transaction_id,
                    account_id,
                    transaction_timestamp,
                    mcc_code,
                    channel,
                    amount,
                    txn_type,
                    counterparty_id,
                    currency,
                    is_reversal,
                    abs_amount,
                    signed_amount
                FROM transactions
                ORDER BY account_id, transaction_timestamp, transaction_id
            ) TO {_sql_quote(out)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
            """
        )
    finally:
        con.close()
    return out


def extract_bipartite_subgraph(
    con: duckdb.DuckDBPyConnection,
    seed_accounts: Iterable[str],
    hops: int = 2,
    max_nodes: int = 250,
    max_edges: int = 500,
    start_ts: str | None = None,
    end_ts: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Extract a bounded, label-free bipartite graph: `ACCOUNT <-> COUNTERPARTY`.

    `CP_*` identifiers are kept strictly distinct from `ACCT_*` identifiers via
    `node_type` (`'account'` vs `'counterparty'`). Expansion stops once `max_nodes`
    or `max_edges` is reached, keeping visualisations safe on laptop RAM.
    """
    if hops not in (1, 2):
        raise ValueError("hops must be 1 or 2.")
    if max_nodes < 1 or max_edges < 1:
        raise ValueError("max_nodes and max_edges must be positive.")

    seeds = sorted({str(a).strip() for a in seed_accounts if str(a).strip()})
    empty_nodes = pd.DataFrame(columns=["node_id", "node_type", "is_seed"])
    empty_edges = pd.DataFrame(
        columns=[
            "account_id",
            "counterparty_id",
            "txn_count",
            "gross_credit_inr",
            "gross_debit_inr",
            "net_signed_inr",
            "reversal_count",
            "first_ts",
            "last_ts",
            "currency",
        ]
    )
    if not seeds:
        return {"nodes": empty_nodes, "edges": empty_edges}

    time_clauses = []
    if start_ts is not None:
        ts_lo = pd.Timestamp(start_ts).strftime("%Y-%m-%d %H:%M:%S")
        time_clauses.append(f"transaction_timestamp >= TIMESTAMP '{ts_lo}'")
    if end_ts is not None:
        ts_hi = pd.Timestamp(end_ts).strftime("%Y-%m-%d %H:%M:%S")
        time_clauses.append(f"transaction_timestamp <= TIMESTAMP '{ts_hi}'")
    where_ts = ("WHERE " + " AND ".join(time_clauses)) if time_clauses else ""

    seed_sql = _sql_str_list(seeds)
    # Hop 1: top edges incident to seed accounts.
    hop1_sql = f"""
        SELECT
            account_id,
            counterparty_id,
            count(*) AS txn_count,
            sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_credit_inr,
            sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END)
                AS gross_debit_inr,
            sum(signed_amount) AS net_signed_inr,
            sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS reversal_count,
            min(transaction_timestamp) AS first_ts,
            max(transaction_timestamp) AS last_ts,
            'INR' AS currency
        FROM transactions
        {where_ts}
        {"AND" if where_ts else "WHERE"} account_id IN ({seed_sql})
        GROUP BY account_id, counterparty_id
        ORDER BY txn_count DESC, account_id, counterparty_id
        LIMIT {int(max_edges)}
    """
    edges_df = con.execute(hop1_sql).df()
    if edges_df.empty:
        seed_nodes = pd.DataFrame(
            {"node_id": seeds[:max_nodes], "node_type": "account", "is_seed": True}
        )
        return {"nodes": seed_nodes, "edges": empty_edges}

    # Hop 2: pull peer accounts sharing hop-1 counterparties (capped by remaining edge budget).
    if hops == 2 and len(edges_df) < max_edges:
        cp_ids = sorted(edges_df["counterparty_id"].astype(str).unique().tolist())
        cp_cap = max(max_nodes - len(seeds), 1)
        cp_ids = cp_ids[:cp_cap]
        remaining = int(max_edges - len(edges_df))
        cp_sql = _sql_str_list(cp_ids)
        hop2_sql = f"""
            SELECT
                account_id,
                counterparty_id,
                count(*) AS txn_count,
                sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END)
                    AS gross_credit_inr,
                sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END)
                    AS gross_debit_inr,
                sum(signed_amount) AS net_signed_inr,
                sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS reversal_count,
                min(transaction_timestamp) AS first_ts,
                max(transaction_timestamp) AS last_ts,
                'INR' AS currency
            FROM transactions
            {where_ts}
            {"AND" if where_ts else "WHERE"} counterparty_id IN ({cp_sql})
              AND account_id NOT IN ({seed_sql})
            GROUP BY account_id, counterparty_id
            ORDER BY txn_count DESC, account_id, counterparty_id
            LIMIT {remaining}
        """
        hop2_df = con.execute(hop2_sql).df()
        if not hop2_df.empty:
            edges_df = pd.concat([edges_df, hop2_df], ignore_index=True)

    # Enforce strict node cap while always retaining seeds first.
    seed_set = set(seeds)
    kept_nodes: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str]] = set()
    for a in seeds:
        key = ("account", a)
        if key not in seen and len(kept_nodes) < max_nodes:
            seen.add(key)
            kept_nodes.append((a, "account", True))

    edges_df = edges_df.sort_values(
        ["txn_count", "account_id", "counterparty_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    kept_edge_idx: list[int] = []
    for idx, row in enumerate(edges_df.itertuples(index=False)):
        a_key = ("account", str(row.account_id))
        c_key = ("counterparty", str(row.counterparty_id))
        needed = int(a_key not in seen) + int(c_key not in seen)
        if len(kept_nodes) + needed > max_nodes:
            continue
        if a_key not in seen:
            seen.add(a_key)
            kept_nodes.append((str(row.account_id), "account", str(row.account_id) in seed_set))
        if c_key not in seen:
            seen.add(c_key)
            kept_nodes.append((str(row.counterparty_id), "counterparty", False))
        kept_edge_idx.append(idx)

    edges_out = edges_df.iloc[kept_edge_idx].head(max_edges).reset_index(drop=True)
    nodes_out = pd.DataFrame(kept_nodes, columns=["node_id", "node_type", "is_seed"])
    return {"nodes": nodes_out, "edges": edges_out}


def load_nfpc_split_frames(
    con: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return `(train_targets, test_accounts, linkage)` with labels strictly separated."""
    train_targets = con.execute(
        "SELECT account_id, is_mule FROM train_targets ORDER BY account_id"
    ).df()
    test_accounts = con.execute(
        "SELECT account_id FROM test_accounts ORDER BY account_id"
    ).df()
    linkage = con.execute(
        "SELECT customer_id, account_id FROM customer_account_linkage ORDER BY account_id"
    ).df()
    overlap = set(train_targets["account_id"]) & set(test_accounts["account_id"])
    if overlap:
        raise ValueError(f"Train/test account overlap detected ({len(overlap)} accounts).")
    return train_targets, test_accounts, linkage


def customer_grouped_folds(
    train_targets: pd.DataFrame,
    linkage: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold splits grouped by `customer_id`.

    Ensures accounts belonging to the same multi-account customer never straddle
    train and validation folds. Raises if any training account lacks a customer_id.
    """
    merged = train_targets[["account_id", "is_mule"]].merge(
        linkage[["account_id", "customer_id"]], on="account_id", how="left"
    )
    if merged["customer_id"].isna().any():
        missing = int(merged["customer_id"].isna().sum())
        raise ValueError(f"{missing} training accounts lack customer_id in linkage table.")

    y = merged["is_mule"].to_numpy(dtype=int)
    groups = merged["customer_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(merged)), y, groups))
    for tr_idx, va_idx in folds:
        tr_cust = set(groups[tr_idx])
        va_cust = set(groups[va_idx])
        if tr_cust & va_cust:
            raise RuntimeError("Customer leakage detected across generated CV folds.")
    return folds
