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

    def get_population_stats(self, cols: list[str]) -> dict[str, dict[str, float]]:
        """Compute population median and p90 over active accounts for feature comparisons."""
        cache = getattr(self, "_pop_stats_cache", None)
        if cache is not None:
            return cache
        feat_pq = self.settings.account_features_parquet
        if not feat_pq.is_file():
            return {}
        safe_cols = [c for c in cols if _SAFE_COL_RE.match(c)]
        exprs = []
        for c in safe_cols:
            exprs.append(f"quantile_cont({c}, 0.50) AS {c}__med")
            exprs.append(f"quantile_cont({c}, 0.90) AS {c}__p90")
        con = self._connect()
        try:
            row = con.execute(
                f"SELECT {', '.join(exprs)} FROM read_parquet({self._quote(feat_pq)}) "
                "WHERE has_tx = 1"
            ).fetchone()
        finally:
            con.close()
        out: dict[str, dict[str, float]] = {}
        for i, c in enumerate(safe_cols):
            med, p90 = row[2 * i], row[2 * i + 1]
            out[c] = {
                "median": float(med) if med is not None else 0.0,
                "p90": float(p90) if p90 is not None else 0.0,
            }
        self._pop_stats_cache = out
        return out

    def overview_analytics(self, snapshot_path: Path | None) -> dict:
        """Real dataset activity buckets, yearly tx counts, and split score histograms."""
        tx_pq = self.settings.transactions_parquet
        feat_pq = self.settings.account_features_parquet
        con = self._connect()
        try:
            yearly_rows = con.execute(
                f"""
                SELECT strftime(transaction_timestamp, '%Y') AS yr, count(*) AS cnt
                FROM read_parquet({self._quote(tx_pq)})
                GROUP BY 1 ORDER BY 1
                """
            ).fetchall()
            bucket_rows = con.execute(
                f"""
                SELECT tier, count(*) AS cnt FROM (
                    SELECT CASE
                        WHEN tx_cnt = 0 THEN '0 txns'
                        WHEN tx_cnt <= 10 THEN '1–10'
                        WHEN tx_cnt <= 100 THEN '11–100'
                        WHEN tx_cnt <= 1000 THEN '101–1,000'
                        ELSE '1,001+'
                    END AS tier,
                    CASE
                        WHEN tx_cnt = 0 THEN 0
                        WHEN tx_cnt <= 10 THEN 1
                        WHEN tx_cnt <= 100 THEN 2
                        WHEN tx_cnt <= 1000 THEN 3
                        ELSE 4
                    END AS ord
                    FROM read_parquet({self._quote(feat_pq)})
                )
                GROUP BY tier, ord ORDER BY ord
                """
            ).fetchall()

            def score_hist(source: str) -> list[dict]:
                if snapshot_path is None or not snapshot_path.is_file():
                    return []
                rows = con.execute(
                    f"""
                    SELECT
                        least(cast(floor(model_score * 10.0) AS INTEGER), 9) AS b,
                        count(*) AS cnt
                    FROM read_parquet({self._quote(snapshot_path)})
                    WHERE prediction_source = ?
                    GROUP BY 1
                    """,
                    [source],
                ).fetchall()
                counts = {int(r[0]): int(r[1]) for r in rows}
                bins = []
                for b in range(10):
                    lo = round(b * 0.1, 1)
                    hi = round((b + 1) * 0.1, 1)
                    bins.append({
                        "bucket": f"{lo:.1f}–{hi:.1f}",
                        "low": lo,
                        "high": hi,
                        "count": counts.get(b, 0),
                    })
                return bins

            hist_frozen = score_hist("frozen_baseline_v1")
            hist_oof = score_hist("cv_oof")
        finally:
            con.close()

        return {
            "yearly_tx_volume": [
                {"year": str(r[0]), "tx_count": int(r[1])} for r in yearly_rows
            ],
            "activity_buckets": [
                {"tier": str(r[0]), "accounts": int(r[1])} for r in bucket_rows
            ],
            "score_histogram_frozen": hist_frozen,
            "score_histogram_oof": hist_oof,
        }

    def query_accounts_enriched(
        self,
        snapshot_path: Path | None,
        prediction_source: str,
        cases_map: dict[str, dict],
        q: str | None = None,
        min_score: float | None = None,
        max_score: float | None = None,
        has_tx: bool | None = None,
        case_status: str | None = None,
        sort_by: str = "model_score",
        sort_dir: str = "desc",
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[dict], int]:
        """Paginated account triage table filtered strictly by one `prediction_source`."""
        feat_pq = self.settings.account_features_parquet
        if not feat_pq.is_file():
            raise FileNotFoundError("Account features Parquet cache is unavailable.")

        sort_map = {
            "model_score": "p.model_score",
            "tx_cnt": "f.tx_cnt",
            "distinct_cp_cnt": "f.distinct_cp_cnt",
            "gross_credit_inr": "f.gross_credit_inr",
            "gross_debit_inr": "f.gross_debit_inr",
            "account_id": "f.account_id",
        }
        order_col = sort_map.get(sort_by, "p.model_score")
        order_dir = "ASC" if sort_dir.lower() == "asc" else "DESC"

        if snapshot_path is None or not snapshot_path.is_file():
            return [], 0

        clauses: list[str] = ["p.prediction_source = ?"]
        params: list[object] = [prediction_source]
        if q:
            clauses.append("f.account_id ILIKE ?")
            params.append(f"%{q.strip()}%")
        if min_score is not None:
            clauses.append("p.model_score >= ?")
            params.append(float(min_score))
        if max_score is not None:
            clauses.append("p.model_score <= ?")
            params.append(float(max_score))
        if has_tx is not None:
            clauses.append("f.has_tx = ?")
            params.append(1 if has_tx else 0)

        con = self._connect()
        try:
            # Handle optional case_status filter cleanly via bounded temp relation.
            if case_status:
                if case_status == "open":
                    non_open = [aid for aid, c in cases_map.items() if c["status"] != "open"]
                    if non_open:
                        ph = ", ".join(["?"] * len(non_open))
                        clauses.append(f"f.account_id NOT IN ({ph})")
                        params.extend(non_open)
                else:
                    matched = [aid for aid, c in cases_map.items() if c["status"] == case_status]
                    if not matched:
                        return [], 0
                    ph = ", ".join(["?"] * len(matched))
                    clauses.append(f"f.account_id IN ({ph})")
                    params.extend(matched)

            where_sql = "WHERE " + " AND ".join(clauses)
            join_sql = (
                f"FROM read_parquet({self._quote(snapshot_path)}) p "
                f"JOIN read_parquet({self._quote(feat_pq)}) f USING (account_id)"
            )
            total = int(
                con.execute(f"SELECT count(*) {join_sql} {where_sql}", params).fetchone()[0]
            )
            rows = con.execute(
                f"""
                SELECT
                    f.account_id,
                    p.model_score,
                    p.score_display_label,
                    p.prediction_source,
                    p.split_role,
                    p.rank,
                    f.has_tx,
                    f.tx_cnt,
                    f.distinct_cp_cnt,
                    f.gross_credit_inr,
                    f.gross_debit_inr,
                    f.reversal_cnt,
                    f.shared_cp_cnt,
                    f.two_hop_peer_acct_cnt
                {join_sql}
                {where_sql}
                ORDER BY {order_col} {order_dir}, f.account_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
        finally:
            con.close()

        items = []
        for r in rows:
            aid = str(r[0])
            items.append({
                "account_id": aid,
                "model_score": float(r[1]) if r[1] is not None else None,
                "score_display_label": str(r[2]),
                "prediction_source": str(r[3]) if r[3] is not None else None,
                "split_role": str(r[4]),
                "rank": int(r[5]) if r[5] is not None else None,
                "has_tx": bool(int(r[6])),
                "tx_cnt": int(r[7]),
                "distinct_cp_cnt": int(r[8]),
                "gross_credit_inr": float(r[9]),
                "gross_debit_inr": float(r[10]),
                "reversal_cnt": int(r[11]),
                "shared_cp_cnt": int(r[12]),
                "two_hop_peer_acct_cnt": int(r[13]),
                "case_status": cases_map.get(aid, {}).get("status", "open"),
            })
        return items, total

    def get_account_features_row(self, account_id: str) -> dict | None:
        feat_pq = self.settings.account_features_parquet
        if not feat_pq.is_file():
            return None
        con = self._connect()
        try:
            rel = con.execute(
                f"SELECT * FROM read_parquet({self._quote(feat_pq)}) WHERE account_id = ? LIMIT 1",
                [account_id],
            )
            row = rel.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in rel.description]
        finally:
            con.close()
        out: dict = {}
        for c, v in zip(cols, row, strict=False):
            if hasattr(v, "isoformat"):
                out[c] = v.isoformat()
            elif isinstance(v, (float, int)) and pd.isna(v):
                out[c] = None
            else:
                out[c] = v
        assert_no_leaky_columns(out.keys())
        return out

    def get_account_prediction(self, account_id: str, snapshot_path: Path | None) -> dict | None:
        if snapshot_path is None or not snapshot_path.is_file():
            return None
        con = self._connect()
        try:
            rel = con.execute(
                f"""
                SELECT account_id, model_version, dataset_fingerprint, feature_version,
                       prediction_source, prediction_timestamp, model_score,
                       score_display_label, split_role, has_tx, rank
                FROM read_parquet({self._quote(snapshot_path)})
                WHERE account_id = ? LIMIT 1
                """,
                [account_id],
            )
            row = rel.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in rel.description]
        finally:
            con.close()
        return dict(zip(cols, row, strict=False))

    def query_account_transactions(
        self,
        account_id: str,
        limit: int = 25,
        offset: int = 0,
        txn_type: str | None = None,
        is_reversal: bool | None = None,
        sort_dir: str = "desc",
    ) -> tuple[list[dict], int]:
        tx_pq = self.settings.transactions_parquet
        if not tx_pq.is_file():
            return [], 0
        clauses = ["account_id = ?"]
        params: list[object] = [account_id]
        if txn_type in ("D", "C"):
            clauses.append("txn_type = ?")
            params.append(txn_type)
        if is_reversal is not None:
            clauses.append("is_reversal = ?")
            params.append(bool(is_reversal))
        where_sql = "WHERE " + " AND ".join(clauses)
        order_sql = "ASC" if sort_dir.lower() == "asc" else "DESC"
        con = self._connect()
        try:
            total = int(
                con.execute(
                    f"SELECT count(*) FROM read_parquet({self._quote(tx_pq)}) {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = con.execute(
                f"""
                SELECT transaction_id, transaction_timestamp, txn_type, amount,
                       signed_amount, is_reversal, currency, channel, mcc_code, counterparty_id
                FROM read_parquet({self._quote(tx_pq)})
                {where_sql}
                ORDER BY transaction_timestamp {order_sql}, transaction_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
        finally:
            con.close()
        return [
            {
                "transaction_id": str(r[0]),
                "transaction_timestamp": str(r[1]),
                "txn_type": str(r[2]),
                "amount": float(r[3]),
                "signed_amount": float(r[4]),
                "is_reversal": bool(r[5]),
                "currency": str(r[6]),
                "channel": str(r[7]),
                "mcc_code": int(r[8]),
                "counterparty_id": str(r[9]),
            }
            for r in rows
        ], total

    def query_account_monthly_activity(self, account_id: str) -> list[dict]:
        tx_pq = self.settings.transactions_parquet
        if not tx_pq.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                f"""
                SELECT
                    strftime(transaction_timestamp, '%Y-%m') AS month,
                    count(*) AS tx_cnt,
                    sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END),
                    sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END),
                    sum(CASE WHEN is_reversal THEN 1 ELSE 0 END)
                FROM read_parquet({self._quote(tx_pq)})
                WHERE account_id = ?
                GROUP BY 1 ORDER BY 1
                """,
                [account_id],
            ).fetchall()
        finally:
            con.close()
        return [
            {
                "month": str(r[0]),
                "tx_count": int(r[1]),
                "gross_credit_inr": float(r[2]),
                "gross_debit_inr": float(r[3]),
                "reversal_count": int(r[4]),
            }
            for r in rows
        ]

    def query_account_counterparties(self, account_id: str, limit: int = 15) -> list[dict]:
        tx_pq = self.settings.transactions_parquet
        if not tx_pq.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                f"""
                WITH mine AS (
                    SELECT
                        counterparty_id,
                        count(*) AS txn_cnt,
                        sum(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) AS c_cnt,
                        sum(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) AS d_cnt,
                        sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END)
                            AS g_c,
                        sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END)
                            AS g_d,
                        sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS rev_cnt
                    FROM read_parquet({self._quote(tx_pq)})
                    WHERE account_id = ?
                    GROUP BY 1
                    ORDER BY txn_cnt DESC, counterparty_id ASC
                    LIMIT ?
                ),
                deg AS (
                    SELECT t.counterparty_id, count(DISTINCT t.account_id) AS shared_accts
                    FROM read_parquet({self._quote(tx_pq)}) t
                    JOIN mine m USING (counterparty_id)
                    GROUP BY 1
                )
                SELECT m.counterparty_id, m.txn_cnt, m.c_cnt, m.d_cnt, m.g_c, m.g_d,
                       m.rev_cnt, coalesce(d.shared_accts, 1)
                FROM mine m
                LEFT JOIN deg d USING (counterparty_id)
                ORDER BY m.txn_cnt DESC, m.counterparty_id ASC
                """,
                [account_id, int(limit)],
            ).fetchall()
        finally:
            con.close()
        out = []
        for r in rows:
            c_cnt, d_cnt = int(r[2]), int(r[3])
            direction = (
                "bidirectional" if (c_cnt > 0 and d_cnt > 0)
                else ("credit" if c_cnt > 0 else "debit")
            )
            out.append({
                "counterparty_id": str(r[0]),
                "txn_count": int(r[1]),
                "credit_count": c_cnt,
                "debit_count": d_cnt,
                "gross_credit_inr": float(r[4]),
                "gross_debit_inr": float(r[5]),
                "reversal_count": int(r[6]),
                "shared_account_count": int(r[7]),
                "direction": direction,
            })
        return out

    def query_bipartite_subgraph(
        self,
        seed_accounts: list[str],
        hops: int = 2,
        max_nodes: int = 120,
        max_edges: int = 250,
        snapshot_path: Path | None = None,
    ) -> dict:
        """Bounded, label-free bipartite graph `ACCOUNT <-> COUNTERPARTY`."""
        tx_pq = self.settings.transactions_parquet
        if not tx_pq.is_file() or not seed_accounts:
            return {"nodes": [], "edges": [], "truncated": False}
        seeds = sorted({s.strip() for s in seed_accounts if s.strip()})[:5]
        ph_s = ", ".join(["?"] * len(seeds))

        con = self._connect()
        try:
            hop1_rows = con.execute(
                f"""
                SELECT
                    account_id, counterparty_id, count(*) AS txn_cnt,
                    sum(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) AS c_cnt,
                    sum(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) AS d_cnt,
                    sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END),
                    sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END),
                    sum(signed_amount),
                    sum(CASE WHEN is_reversal THEN 1 ELSE 0 END),
                    min(transaction_timestamp), max(transaction_timestamp)
                FROM read_parquet({self._quote(tx_pq)})
                WHERE account_id IN ({ph_s})
                GROUP BY account_id, counterparty_id
                ORDER BY txn_cnt DESC, account_id, counterparty_id
                LIMIT ?
                """,
                [*seeds, int(max_edges) + 1],
            ).fetchall()
            truncated = len(hop1_rows) > max_edges
            edge_rows = list(hop1_rows[:max_edges])

            if hops == 2 and edge_rows and len(edge_rows) < max_edges:
                cp_ids = sorted({str(r[1]) for r in edge_rows})[: max(max_nodes - len(seeds), 1)]
                ph_cp = ", ".join(["?"] * len(cp_ids))
                rem = int(max_edges - len(edge_rows))
                hop2_rows = con.execute(
                    f"""
                    SELECT
                        account_id, counterparty_id, count(*) AS txn_cnt,
                        sum(CASE WHEN txn_type = 'C' THEN 1 ELSE 0 END) AS c_cnt,
                        sum(CASE WHEN txn_type = 'D' THEN 1 ELSE 0 END) AS d_cnt,
                        sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0.0 END),
                        sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0.0 END),
                        sum(signed_amount),
                        sum(CASE WHEN is_reversal THEN 1 ELSE 0 END),
                        min(transaction_timestamp), max(transaction_timestamp)
                    FROM read_parquet({self._quote(tx_pq)})
                    WHERE counterparty_id IN ({ph_cp})
                      AND account_id NOT IN ({ph_s})
                    GROUP BY account_id, counterparty_id
                    ORDER BY txn_cnt DESC, account_id, counterparty_id
                    LIMIT ?
                    """,
                    [*cp_ids, *seeds, rem + 1],
                ).fetchall()
                if len(hop2_rows) > rem:
                    truncated = True
                edge_rows.extend(hop2_rows[:rem])

            # Enforce hard node cap deterministically while retaining seed accounts first.
            seed_set = set(seeds)
            seen_nodes: dict[str, tuple[str, bool]] = {}
            for a in seeds:
                if len(seen_nodes) < max_nodes:
                    seen_nodes[a] = ("account", True)

            kept_edges = []
            for r in edge_rows:
                aid, cid = str(r[0]), str(r[1])
                need = int(aid not in seen_nodes) + int(cid not in seen_nodes)
                if len(seen_nodes) + need > max_nodes:
                    truncated = True
                    continue
                if aid not in seen_nodes:
                    seen_nodes[aid] = ("account", aid in seed_set)
                if cid not in seen_nodes:
                    seen_nodes[cid] = ("counterparty", False)
                kept_edges.append(r)

            acct_ids = [nid for nid, (nt, _) in seen_nodes.items() if nt == "account"]
            score_map: dict[str, tuple[float, str]] = {}
            if snapshot_path is not None and snapshot_path.is_file() and acct_ids:
                ph_a = ", ".join(["?"] * len(acct_ids))
                s_rows = con.execute(
                    f"""
                    SELECT account_id, model_score, prediction_source
                    FROM read_parquet({self._quote(snapshot_path)})
                    WHERE account_id IN ({ph_a})
                    """,
                    acct_ids,
                ).fetchall()
                for sr in s_rows:
                    score_map[str(sr[0])] = (float(sr[1]), str(sr[2]))
        finally:
            con.close()

        degree: dict[str, int] = {nid: 0 for nid in seen_nodes}
        edges_out = []
        for idx, r in enumerate(kept_edges):
            aid, cid = str(r[0]), str(r[1])
            c_cnt, d_cnt = int(r[3]), int(r[4])
            degree[aid] = degree.get(aid, 0) + 1
            degree[cid] = degree.get(cid, 0) + 1
            direction = (
                "bidirectional" if (c_cnt > 0 and d_cnt > 0)
                else ("credit" if c_cnt > 0 else "debit")
            )
            # Arrow reflects primary flow direction for visual clarity.
            src, tgt = (cid, aid) if (c_cnt >= d_cnt) else (aid, cid)
            edges_out.append({
                "id": f"e{idx}_{aid}_{cid}",
                "source": src,
                "target": tgt,
                "account_id": aid,
                "counterparty_id": cid,
                "txn_count": int(r[2]),
                "credit_count": c_cnt,
                "debit_count": d_cnt,
                "gross_credit_inr": float(r[5]),
                "gross_debit_inr": float(r[6]),
                "net_signed_inr": float(r[7]),
                "reversal_count": int(r[8]),
                "direction": direction,
                "currency": "INR",
                "first_ts": str(r[9]) if r[9] is not None else None,
                "last_ts": str(r[10]) if r[10] is not None else None,
            })

        nodes_out = []
        for nid, (nt, is_seed) in seen_nodes.items():
            sc = score_map.get(nid)
            nodes_out.append({
                "id": nid,
                "node_type": nt,
                "is_seed": is_seed,
                "label": nid,
                "degree_in_view": degree.get(nid, 0),
                "model_score": sc[0] if sc else None,
                "prediction_source": sc[1] if sc else None,
            })

        return {"nodes": nodes_out, "edges": edges_out, "truncated": truncated}

    def revalidate_dataset(self) -> dict[str, int]:
        """Run read-only integrity checks over Parquet and split CSVs."""
        tx_pq = self.settings.transactions_parquet
        feat_pq = self.settings.account_features_parquet
        train_csv = self.settings.train_labels_csv
        test_csv = self.settings.test_accounts_csv
        con = self._connect()
        try:
            checks = {
                "tx_rows": int(
                    con.execute(f"SELECT count(*) FROM read_parquet({self._quote(tx_pq)})")
                    .fetchone()[0]
                ),
                "tx_reversal_rows": int(
                    con.execute(
                        f"SELECT count(*) FROM read_parquet({self._quote(tx_pq)}) "
                        "WHERE is_reversal"
                    ).fetchone()[0]
                ),
                "tx_null_keys": int(
                    con.execute(
                        f"SELECT count(*) FROM read_parquet({self._quote(tx_pq)}) "
                        "WHERE transaction_id IS NULL OR account_id IS NULL "
                        "OR transaction_timestamp IS NULL OR counterparty_id IS NULL "
                        "OR amount IS NULL"
                    ).fetchone()[0]
                ),
                "feature_accounts": int(
                    con.execute(f"SELECT count(*) FROM read_parquet({self._quote(feat_pq)})")
                    .fetchone()[0]
                ),
                "cp_account_overlap": int(
                    con.execute(
                        f"SELECT count(DISTINCT t.counterparty_id) "
                        f"FROM read_parquet({self._quote(tx_pq)}) t "
                        f"JOIN read_parquet({self._quote(feat_pq)}) a "
                        "ON t.counterparty_id = a.account_id"
                    ).fetchone()[0]
                ),
            }
            if train_csv.is_file() and test_csv.is_file():
                checks["train_test_overlap"] = int(
                    con.execute(
                        f"SELECT count(*) FROM read_csv({self._quote(train_csv)}, "
                        "header=true, columns={'account_id':'VARCHAR','is_mule':'BIGINT',"
                        "'mule_flag_date':'DATE','alert_reason':'VARCHAR',"
                        "'flagged_by_branch':'DOUBLE'}, "
                        "nullstr=['','NA','NULL','null','None']) tr "
                        f"JOIN read_csv({self._quote(test_csv)}, header=true, "
                        "columns={'account_id':'VARCHAR'}) te USING (account_id)"
                    ).fetchone()[0]
                )
        finally:
            con.close()
        return checks
