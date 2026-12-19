"""SQLite metadata store for datasets, model registry, and detection runs.

Transaction data and prediction snapshots live in Parquet/DuckDB — SQLite holds
only lightweight application metadata using parameterized queries throughout.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id           TEXT PRIMARY KEY,
    display_name         TEXT NOT NULL,
    source_alias         TEXT NOT NULL,
    currency             TEXT NOT NULL,
    transaction_count    INTEGER NOT NULL,
    account_count        INTEGER NOT NULL,
    active_account_count INTEGER NOT NULL,
    zero_tx_account_count INTEGER NOT NULL,
    counterparty_count   INTEGER NOT NULL,
    train_account_count  INTEGER NOT NULL,
    test_account_count   INTEGER NOT NULL,
    min_timestamp        TEXT,
    max_timestamp        TEXT,
    sha256_transactions  TEXT,
    sha256_features      TEXT,
    validation_status    TEXT NOT NULL,
    processing_status    TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    model_id               TEXT PRIMARY KEY,
    model_version          TEXT NOT NULL,
    display_name           TEXT NOT NULL,
    algorithm              TEXT NOT NULL,
    feature_version        TEXT NOT NULL,
    feature_list_sha256    TEXT NOT NULL,
    n_numeric_features     INTEGER NOT NULL,
    n_categorical_features INTEGER NOT NULL,
    n_total_features       INTEGER NOT NULL,
    oof_score_col          TEXT NOT NULL,
    artifact_filename      TEXT NOT NULL,
    artifact_sha256        TEXT NOT NULL,
    manifest_json          TEXT NOT NULL,
    is_default             INTEGER NOT NULL DEFAULT 0,
    registered_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_runs (
    run_id            TEXT PRIMARY KEY,
    dataset_id        TEXT NOT NULL REFERENCES datasets(dataset_id),
    model_id          TEXT NOT NULL REFERENCES models(model_id),
    model_version     TEXT NOT NULL,
    feature_version   TEXT NOT NULL,
    dataset_sha256    TEXT NOT NULL,
    status            TEXT NOT NULL,
    progress_pct      INTEGER NOT NULL DEFAULT 0,
    total_accounts    INTEGER NOT NULL DEFAULT 0,
    train_oof_count   INTEGER NOT NULL DEFAULT 0,
    test_scored_count INTEGER NOT NULL DEFAULT 0,
    zero_tx_count     INTEGER NOT NULL DEFAULT 0,
    snapshot_filename TEXT,
    error_message     TEXT,
    started_at        TEXT NOT NULL,
    completed_at      TEXT
);

CREATE TABLE IF NOT EXISTS account_cases (
    account_id  TEXT PRIMARY KEY,
    status      TEXT NOT NULL DEFAULT 'open',
    analyst_tag TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_notes (
    note_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    author     TEXT NOT NULL DEFAULT 'investigator',
    body       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_case_notes_account ON case_notes(account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS case_events (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor      TEXT NOT NULL DEFAULT 'investigator',
    summary    TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_case_events_account ON case_events(account_id, created_at DESC);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class MetadataStore:
    """Thin parameterized SQLite repository for backend metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def upsert_dataset(self, record: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, display_name, source_alias, currency,
                    transaction_count, account_count, active_account_count,
                    zero_tx_account_count, counterparty_count, train_account_count,
                    test_account_count, min_timestamp, max_timestamp,
                    sha256_transactions, sha256_features, validation_status,
                    processing_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    display_name=excluded.display_name,
                    source_alias=excluded.source_alias,
                    currency=excluded.currency,
                    transaction_count=excluded.transaction_count,
                    account_count=excluded.account_count,
                    active_account_count=excluded.active_account_count,
                    zero_tx_account_count=excluded.zero_tx_account_count,
                    counterparty_count=excluded.counterparty_count,
                    train_account_count=excluded.train_account_count,
                    test_account_count=excluded.test_account_count,
                    min_timestamp=excluded.min_timestamp,
                    max_timestamp=excluded.max_timestamp,
                    sha256_transactions=excluded.sha256_transactions,
                    sha256_features=excluded.sha256_features,
                    validation_status=excluded.validation_status,
                    processing_status=excluded.processing_status,
                    updated_at=excluded.updated_at
                """,
                (
                    record["dataset_id"],
                    record["display_name"],
                    record["source_alias"],
                    record["currency"],
                    int(record["transaction_count"]),
                    int(record["account_count"]),
                    int(record["active_account_count"]),
                    int(record["zero_tx_account_count"]),
                    int(record["counterparty_count"]),
                    int(record["train_account_count"]),
                    int(record["test_account_count"]),
                    record.get("min_timestamp"),
                    record.get("max_timestamp"),
                    record.get("sha256_transactions"),
                    record.get("sha256_features"),
                    record["validation_status"],
                    record["processing_status"],
                    record["updated_at"],
                ),
            )

    def get_dataset(self, dataset_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()
        return dict(row) if row else None

    def upsert_model(self, manifest: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    model_id, model_version, display_name, algorithm,
                    feature_version, feature_list_sha256, n_numeric_features,
                    n_categorical_features, n_total_features, oof_score_col,
                    artifact_filename, artifact_sha256, manifest_json,
                    is_default, registered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    model_version=excluded.model_version,
                    display_name=excluded.display_name,
                    algorithm=excluded.algorithm,
                    feature_version=excluded.feature_version,
                    feature_list_sha256=excluded.feature_list_sha256,
                    n_numeric_features=excluded.n_numeric_features,
                    n_categorical_features=excluded.n_categorical_features,
                    n_total_features=excluded.n_total_features,
                    oof_score_col=excluded.oof_score_col,
                    artifact_filename=excluded.artifact_filename,
                    artifact_sha256=excluded.artifact_sha256,
                    manifest_json=excluded.manifest_json,
                    is_default=excluded.is_default,
                    registered_at=excluded.registered_at
                """,
                (
                    manifest["model_id"],
                    manifest["model_version"],
                    manifest["display_name"],
                    manifest["algorithm"],
                    manifest["feature_version"],
                    manifest["feature_list_sha256"],
                    int(manifest["n_numeric_features"]),
                    int(manifest["n_categorical_features"]),
                    int(manifest["n_total_features"]),
                    manifest["oof_score_col"],
                    manifest["artifact_filename"],
                    manifest["artifact_sha256"],
                    json.dumps(manifest),
                    1 if manifest.get("is_default") else 0,
                    utc_now_iso(),
                ),
            )

    def list_models(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY is_default DESC, model_id ASC"
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["manifest"] = json.loads(d.pop("manifest_json"))
            out.append(d)
        return out

    def get_model(self, model_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE model_id = ?", (model_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["manifest"] = json.loads(d.pop("manifest_json"))
        return d

    def create_run(self, record: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO detection_runs (
                    run_id, dataset_id, model_id, model_version, feature_version,
                    dataset_sha256, status, progress_pct, total_accounts,
                    train_oof_count, test_scored_count, zero_tx_count,
                    snapshot_filename, error_message, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["run_id"],
                    record["dataset_id"],
                    record["model_id"],
                    record["model_version"],
                    record["feature_version"],
                    record["dataset_sha256"],
                    record["status"],
                    int(record.get("progress_pct", 0)),
                    int(record.get("total_accounts", 0)),
                    int(record.get("train_oof_count", 0)),
                    int(record.get("test_scored_count", 0)),
                    int(record.get("zero_tx_count", 0)),
                    record.get("snapshot_filename"),
                    record.get("error_message"),
                    record["started_at"],
                    record.get("completed_at"),
                ),
            )

    def update_run(self, run_id: str, **fields: object) -> None:
        allowed = {
            "status",
            "progress_pct",
            "total_accounts",
            "train_oof_count",
            "test_scored_count",
            "zero_tx_count",
            "snapshot_filename",
            "error_message",
            "completed_at",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [run_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE detection_runs SET {set_clause} WHERE run_id = ?", params)

    def list_runs(self, limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
        with self.connect() as conn:
            total = int(conn.execute("SELECT count(*) FROM detection_runs").fetchone()[0])
            rows = conn.execute(
                "SELECT * FROM detection_runs ORDER BY started_at DESC, run_id DESC "
                "LIMIT ? OFFSET ?",
                (int(limit), int(offset)),
            ).fetchall()
        return [dict(r) for r in rows], total

    def get_run(self, run_id: str) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_active_run(self) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_runs WHERE status IN ('queued', 'running') "
                "ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_latest_completed_run(self) -> dict | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_runs WHERE status = 'completed' "
                "ORDER BY completed_at DESC, started_at DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_case(self, account_id: str) -> dict:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT account_id, status, analyst_tag, updated_at "
                "FROM account_cases WHERE account_id = ?",
                (account_id,),
            ).fetchone()
        if row:
            return dict(row)
        return {
            "account_id": account_id,
            "status": "open",
            "analyst_tag": None,
            "updated_at": None,
        }

    def list_cases_map(self) -> dict[str, dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT account_id, status, analyst_tag, updated_at FROM account_cases"
            ).fetchall()
        return {str(r["account_id"]): dict(r) for r in rows}

    def upsert_case(
        self, account_id: str, status: str, analyst_tag: str | None = None
    ) -> dict:
        ts = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO account_cases (account_id, status, analyst_tag, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    status=excluded.status,
                    analyst_tag=excluded.analyst_tag,
                    updated_at=excluded.updated_at
                """,
                (account_id, status, analyst_tag, ts),
            )
        return {
            "account_id": account_id,
            "status": status,
            "analyst_tag": analyst_tag,
            "updated_at": ts,
        }

    def list_notes(self, account_id: str, limit: int = 100) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT note_id, account_id, author, body, created_at "
                "FROM case_notes WHERE account_id = ? "
                "ORDER BY created_at DESC, note_id DESC LIMIT ?",
                (account_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_note(self, account_id: str, body: str, author: str = "investigator") -> dict:
        ts = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO case_notes (account_id, author, body, created_at) "
                "VALUES (?, ?, ?, ?)",
                (account_id, author, body, ts),
            )
            note_id = int(cur.lastrowid)
        return {
            "note_id": note_id,
            "account_id": account_id,
            "author": author,
            "body": body,
            "created_at": ts,
        }

    def record_case_event(
        self,
        account_id: str,
        event_type: str,
        summary: str,
        detail: str | None = None,
        actor: str = "investigator",
    ) -> dict:
        ts = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO case_events "
                "(account_id, event_type, actor, summary, detail, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (account_id, event_type, actor, summary, detail, ts),
            )
            event_id = int(cur.lastrowid)
        return {
            "event_id": event_id,
            "account_id": account_id,
            "event_type": event_type,
            "actor": actor,
            "summary": summary,
            "detail": detail,
            "created_at": ts,
        }

    def list_case_events(self, account_id: str, limit: int = 100) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT event_id, account_id, event_type, actor, summary, detail, created_at "
                "FROM case_events WHERE account_id = ? "
                "ORDER BY created_at DESC, event_id DESC LIMIT ?",
                (account_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]
