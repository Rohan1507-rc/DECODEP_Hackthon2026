"""Bounded, read-only DuckDB data access over NFPC Parquet artifacts.

Enforces `memory_limit='1GB'`, parameterized queries, zero full transaction-table
pandas loads, and explicit separation between prediction features and labels.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import duckdb
import pandas as pd

from aml.nfpc_data import assert_no_leaky_columns, open_duckdb

from .config import Settings

_SAFE_COL_RE = re.compile(r"^[a-zA-Z0-9_]+$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DuckDataService:
    """Memory-bounded read-only DuckDB query gateway."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return open_duckdb(
            memory_limit=self.settings.duckdb_memory_limit,
            threads=self.settings.duckdb_threads,
            temp_directory=self.settings.duckdb_temp_dir,
            preserve_insertion_order=False,
        )

    def _quote(self, path: Path) -> str:
        return "'" + path.as_posix().replace("'", "''") + "'"

    def read_dataset_metadata(self) -> dict:
        """Compute live verified metadata directly from Parquet & split CSVs."""
        tx_pq = self.settings.transactions_parquet
        feat_pq = self.settings.account_features_parquet
        train_csv = self.settings.train_labels_csv
        test_csv = self.settings.test_accounts_csv

        if not tx_pq.is_file():
            raise FileNotFoundError("Transactions Parquet cache is unavailable.")
        if not feat_pq.is_file():
            raise FileNotFoundError("Account features Parquet cache is unavailable.")

        con = self._connect()
        try:
            tx_stats = con.execute(
                f"""
                SELECT
                    count(*) AS tx_cnt,
                    count(DISTINCT account_id) AS active_accts,
                    count(DISTINCT counterparty_id) AS cp_cnt,
                    min(transaction_timestamp) AS min_ts,
                    max(transaction_timestamp) AS max_ts
                FROM read_parquet({self._quote(tx_pq)})
                """
            ).fetchone()
            feat_stats = con.execute(
                f"""
                SELECT
                    count(*) AS total_accts,
                    sum(CASE WHEN has_tx = 0 THEN 1 ELSE 0 END) AS zero_tx_accts
                FROM read_parquet({self._quote(feat_pq)})
                """
            ).fetchone()
            train_cnt = (
                int(
                    con.execute(
                        f"SELECT count(*) FROM read_csv({self._quote(train_csv)}, "
                        "header=true, columns={'account_id':'VARCHAR','is_mule':'BIGINT',"
                        "'mule_flag_date':'DATE','alert_reason':'VARCHAR',"
                        "'flagged_by_branch':'DOUBLE'}, "
                        "nullstr=['', 'NA', 'NULL', 'null', 'None'])"
                    ).fetchone()[0]
                )
                if train_csv.is_file()
                else 0
            )
            test_cnt = (
                int(
                    con.execute(
                        f"SELECT count(*) FROM read_csv({self._quote(test_csv)}, "
                        "header=true, columns={'account_id':'VARCHAR'})"
                    ).fetchone()[0]
                )
                if test_csv.is_file()
                else 0
            )
        finally:
            con.close()

        return {
            "dataset_id": self.settings.dataset_id,
            "display_name": self.settings.dataset_display_name,
            "source_alias": self.settings.dataset_source_alias,
            "currency": "INR",
            "transaction_count": int(tx_stats[0]),
            "active_account_count": int(tx_stats[1]),
            "counterparty_count": int(tx_stats[2]),
            "min_timestamp": str(tx_stats[3]) if tx_stats[3] is not None else None,
            "max_timestamp": str(tx_stats[4]) if tx_stats[4] is not None else None,
            "account_count": int(feat_stats[0]),
            "zero_tx_account_count": int(feat_stats[1]),
            "train_account_count": train_cnt,
            "test_account_count": test_cnt,
            "sha256_transactions": sha256_file(tx_pq),
            "sha256_features": sha256_file(feat_pq),
            "validation_status": "verified",
            "processing_status": "ready",
        }

    def load_feature_matrix(self) -> pd.DataFrame:
        """Load compact account-level features (~40k rows, ~25 MB RAM) without labels."""
        feat_pq = self.settings.account_features_parquet
        if not feat_pq.is_file():
            raise FileNotFoundError("Account features Parquet cache is unavailable.")
        con = self._connect()
        try:
            df = con.execute(
                f"SELECT * FROM read_parquet({self._quote(feat_pq)}) ORDER BY account_id"
            ).df()
        finally:
            con.close()
        assert_no_leaky_columns(df.columns)
        if "is_mule" in df.columns:
            raise ValueError("Target column 'is_mule' must never be present in feature table.")
        return df

    def load_split_ids(self) -> tuple[set[str], set[str]]:
        """Return `(train_account_ids, test_account_ids)` without exposing target values."""
        train_csv = self.settings.train_labels_csv
        test_csv = self.settings.test_accounts_csv
        if not train_csv.is_file() or not test_csv.is_file():
            raise FileNotFoundError("Split CSV files (train_labels / test_accounts) missing.")
        con = self._connect()
        try:
            tr_rows = con.execute(
                f"SELECT account_id FROM read_csv({self._quote(train_csv)}, "
                "header=true, columns={'account_id':'VARCHAR','is_mule':'BIGINT',"
                "'mule_flag_date':'DATE','alert_reason':'VARCHAR','flagged_by_branch':'DOUBLE'}, "
                "nullstr=['', 'NA', 'NULL', 'null', 'None'])"
            ).fetchall()
            te_rows = con.execute(
                f"SELECT account_id FROM read_csv({self._quote(test_csv)}, "
                "header=true, columns={'account_id':'VARCHAR'})"
            ).fetchall()
        finally:
            con.close()
        tr_ids = {str(r[0]) for r in tr_rows}
        te_ids = {str(r[0]) for r in te_rows}
        if tr_ids & te_ids:
            raise ValueError("Train/test account overlap detected.")
        return tr_ids, te_ids

    def read_train_audit_labels(
        self,
        limit: int = 25,
        offset: int = 0,
        account_id: str | None = None,
    ) -> tuple[list[dict], int]:
        """Read TRAINING-ONLY labels for explicit audit mode (never test labels)."""
        train_csv = self.settings.train_labels_csv
        if not train_csv.is_file():
            raise FileNotFoundError("Training labels file is unavailable.")
        con = self._connect()
        try:
            base = (
                f"SELECT account_id, is_mule FROM read_csv({self._quote(train_csv)}, "
                "header=true, columns={'account_id':'VARCHAR','is_mule':'BIGINT',"
                "'mule_flag_date':'DATE','alert_reason':'VARCHAR','flagged_by_branch':'DOUBLE'}, "
                "nullstr=['', 'NA', 'NULL', 'null', 'None'])"
            )
            if account_id:
                total = int(
                    con.execute(
                        f"SELECT count(*) FROM ({base}) t WHERE t.account_id = ?",
                        [account_id],
                    ).fetchone()[0]
                )
                rows = con.execute(
                    f"SELECT account_id, is_mule FROM ({base}) t WHERE t.account_id = ? "
                    "ORDER BY account_id LIMIT ? OFFSET ?",
                    [account_id, int(limit), int(offset)],
                ).fetchall()
            else:
                total = int(con.execute(f"SELECT count(*) FROM ({base}) t").fetchone()[0])
                rows = con.execute(
                    f"SELECT account_id, is_mule FROM ({base}) t "
                    "ORDER BY account_id LIMIT ? OFFSET ?",
                    [int(limit), int(offset)],
                ).fetchall()
        finally:
            con.close()
        return [{"account_id": str(r[0]), "is_mule": int(r[1])} for r in rows], total

    def query_run_predictions(
        self,
        snapshot_path: Path,
        limit: int = 25,
        offset: int = 0,
        prediction_source: str | None = None,
        account_query: str | None = None,
        sort_dir: str = "desc",
    ) -> tuple[list[dict], int]:
        """Paginated parameterized read over an immutable run snapshot Parquet."""
        if not snapshot_path.is_file():
            raise FileNotFoundError("Prediction snapshot for this run is unavailable.")
        order_sql = "ASC" if sort_dir.lower() == "asc" else "DESC"
        clauses: list[str] = []
        params: list[object] = []
        if prediction_source:
            clauses.append("prediction_source = ?")
            params.append(prediction_source)
        if account_query:
            clauses.append("account_id ILIKE ?")
            params.append(f"%{account_query.strip()}%")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        con = self._connect()
        try:
            total = int(
                con.execute(
                    f"SELECT count(*) FROM read_parquet({self._quote(snapshot_path)}) {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = con.execute(
                f"""
                SELECT
                    account_id, model_version, dataset_fingerprint, feature_version,
                    prediction_source, prediction_timestamp, model_score,
                    score_display_label, split_role, has_tx, rank
                FROM read_parquet({self._quote(snapshot_path)})
                {where_sql}
                ORDER BY model_score {order_sql}, account_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
        finally:
            con.close()

        cols = [
            "account_id",
            "model_version",
            "dataset_fingerprint",
            "feature_version",
            "prediction_source",
            "prediction_timestamp",
            "model_score",
            "score_display_label",
            "split_role",
            "has_tx",
            "rank",
        ]
        return [dict(zip(cols, r, strict=False)) for r in rows], total

    def write_snapshot_parquet(self, df: pd.DataFrame, out_path: Path) -> None:
        """Persist immutable run prediction snapshot via DuckDB ZSTD Parquet."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for c in df.columns:
            if not _SAFE_COL_RE.match(c):
                raise ValueError(f"Unsafe column name in snapshot: {c!r}.")
        con = self._connect()
        try:
            con.register("_snap_df", df)
            con.execute(
                f"COPY (SELECT * FROM _snap_df ORDER BY rank ASC, account_id ASC) "
                f"TO {self._quote(out_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        finally:
            con.close()
