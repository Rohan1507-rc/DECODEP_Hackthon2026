"""Environment-aware configuration for the MULEGUARD AI backend.

Local filesystem paths remain strictly inside server configuration and must never
be returned in API responses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_WORK_DIR = Path(r"D:\MULEGUARD_DATA\nfpc")
DEFAULT_RAW_DIR = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\EDA-Phase-1"
)
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
DEFAULT_DATASET_ID = "nfpc-phase1"
SCORE_DISPLAY_LABEL = "MODEL SCORE (UNCALIBRATED)"
AUDIT_LABEL_WARNING = "Audit Reference — Not a Model Prediction."


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CORS_ORIGINS
    cleaned = tuple(o.strip() for o in raw.split(",") if o.strip())
    return cleaned or DEFAULT_CORS_ORIGINS


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    app_name: str = "MULEGUARD AI API"
    app_version: str = "0.1.0"
    environment: str = field(default_factory=lambda: os.getenv("MULEGUARD_ENV", "local"))
    work_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MULEGUARD_DATA_DIR", str(DEFAULT_WORK_DIR)))
    )
    raw_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MULEGUARD_RAW_DIR", str(DEFAULT_RAW_DIR)))
    )
    dataset_id: str = DEFAULT_DATASET_ID
    dataset_display_name: str = "National Fraud Prevention Challenge — Phase 1"
    dataset_source_alias: str = "nfpc-phase1 / parquet-cache"
    duckdb_memory_limit: str = field(
        default_factory=lambda: os.getenv("MULEGUARD_DUCKDB_MEMORY_LIMIT", "1GB")
    )
    duckdb_threads: int = field(
        default_factory=lambda: max(1, int(os.getenv("MULEGUARD_DUCKDB_THREADS", "2")))
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_origins(os.getenv("MULEGUARD_CORS_ORIGINS"))
    )
    log_level: str = field(default_factory=lambda: os.getenv("MULEGUARD_LOG_LEVEL", "INFO"))
    max_page_size: int = 100
    default_page_size: int = 25

    @property
    def transactions_parquet(self) -> Path:
        return self.work_dir / "parquet" / "transactions.parquet"

    @property
    def account_features_parquet(self) -> Path:
        return self.work_dir / "features" / "account_features.parquet"

    @property
    def duckdb_temp_dir(self) -> Path:
        return self.work_dir / "duckdb_tmp"

    @property
    def models_dir(self) -> Path:
        return self.work_dir / "models"

    @property
    def runs_dir(self) -> Path:
        return self.models_dir / "runs"

    @property
    def intelligence_dir(self) -> Path:
        return self.work_dir / "intelligence"

    @property
    def network_dir(self) -> Path:
        return self.work_dir / "network"

    @property
    def flow_features_parquet(self) -> Path:
        return self.intelligence_dir / "account_flow_features.parquet"

    @property
    def pattern_features_parquet(self) -> Path:
        return self.intelligence_dir / "account_pattern_features.parquet"

    @property
    def loao_peers_parquet(self) -> Path:
        return self.intelligence_dir / "account_loao_peers.parquet"

    @property
    def cluster_scores_min2_parquet(self) -> Path:
        return self.intelligence_dir / "cluster_risk_scores_min2.parquet"

    @property
    def cluster_scores_min3_parquet(self) -> Path:
        return self.intelligence_dir / "cluster_risk_scores_min3.parquet"

    @property
    def shared_cp_edges_parquet(self) -> Path:
        return self.network_dir / "shared_cp_edges_min2.parquet"

    @property
    def components_parquet(self) -> Path:
        return self.network_dir / "components_min2.parquet"

    @property
    def communities_parquet(self) -> Path:
        return self.network_dir / "communities_min2.parquet"

    @property
    def phase5a_validation_json(self) -> Path:
        return self.intelligence_dir / "phase5a_validation.json"

    @property
    def oof_csv(self) -> Path:
        return self.models_dir / "nfpc_baseline_oof.csv"

    @property
    def baseline_results_json(self) -> Path:
        return self.models_dir / "nfpc_baseline_results.json"

    @property
    def sqlite_path(self) -> Path:
        override = os.getenv("MULEGUARD_SQLITE_PATH")
        return Path(override) if override else (self.work_dir / "app" / "muleguard_app.db")

    @property
    def train_labels_csv(self) -> Path:
        return self.raw_dir / "train_labels.csv"

    @property
    def test_accounts_csv(self) -> Path:
        return self.raw_dir / "test_accounts.csv"


def load_settings() -> Settings:
    return Settings()
