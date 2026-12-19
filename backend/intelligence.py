"""Read-only Phase 5B Intelligence Integration Service.

Bridges precomputed Phase 5A / 5.1 Parquet artifacts and live bounded DuckDB
queries (`aml.nfpc_flow`, `aml.nfpc_network`, `backend.explain_v2`) into the
FastAPI backend without:
- Retraining models or mutating raw datasets / frozen artifacts.
- Loading full transaction tables into pandas.
- Exposing local filesystem paths in responses.
- Blending `cv_oof` and `frozen_baseline_v1` prediction sources.
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from aml.nfpc_cluster_risk import build_shared_cp_backbone, find_connected_components
from aml.nfpc_flow import extract_flow_evidence_events
from aml.nfpc_network import MAX_ALLOWED_HOPS, find_bounded_bipartite_paths

from .config import SCORE_DISPLAY_LABEL, Settings
from .explain_v2 import (
    EvidenceType,
    build_account_explanation_v2,
    build_network_explanation_v2,
    compute_grouped_occlusion_attribution,
)
from .reports import csv_safe_cell

_ACCT_RE = re.compile(r"^ACCT_[A-Za-z0-9_]{1,32}$")
_CP_RE = re.compile(r"^CP_[A-Za-z0-9_]{1,32}$")
_COMP_RE = re.compile(r"^COMP_[0-9]{1,8}$")

_MAX_CLUSTER_COMPARE = 5
_MAX_MEMBER_RETURN = 200
_MAX_SHARED_CP_RETURN = 100
_OVERVIEW_CACHE_TTL_SEC = 60.0

_NETWORK_SORT_COLS = {
    "cluster_priority_score": "cluster_priority_score",
    "raw_topology_score": "raw_topology_score",
    "account_count": "account_count",
    "counterparty_count": "counterparty_count",
    "edge_count": "edge_count",
    "temporal_sync": "temporal_sync",
    "branch_concentration": "branch_concentration",
    "shared_cp_strength": "shared_cp_strength",
}

_STANDARD_NET_LIMITATIONS = [
    "Candidate clusters reflect unsupervised shared-counterparty structure only; "
    "they are NOT confirmed criminal networks or mule rings.",
    "Shared counterparties may represent legitimate merchants, employers, "
    "utilities, or family relationships.",
    "cv_oof (training/evaluation reference) and frozen_baseline_v1 (unlabelled "
    "test) member scores are strictly separated and never averaged together.",
    "Model scores are UNCALIBRATED ranking outputs, NOT probabilities of guilt.",
]


def _sql_quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return round(f, 6) if np.isfinite(f) else None
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    if val is pd.NA:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def validate_account_id(account_id: str) -> str:
    val = str(account_id).strip()
    if not _ACCT_RE.match(val):
        raise ValueError("Invalid account identifier format (expected ACCT_*).")
    return val


def validate_node_id(node_id: str) -> str:
    val = str(node_id).strip()
    if not (_ACCT_RE.match(val) or _CP_RE.match(val)):
        raise ValueError("Invalid node identifier format (expected ACCT_* or CP_*).")
    return val


def validate_component_id(component_id: str) -> str:
    val = str(component_id).strip()
    if not _COMP_RE.match(val):
        raise ValueError("Invalid component identifier format (expected COMP_00001).")
    return val


class IntelligenceService:
    """Bounded, read-only DuckDB + cached artifact integration layer."""

    def __init__(self, settings: Settings, store: Any) -> None:
        self.settings = settings
        self.store = store
        self._lock = threading.Lock()
        self._overview_cache: tuple[float, dict[str, Any]] | None = None
        self._model_cache: dict[str, dict[str, Any]] = {}
        self._ref_vals_cache: dict[str, dict[str, Any]] = {}
        self._min3_graph_cache: (
            tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None
        ) = None
        self._min2_mem_cache: tuple[float, pd.DataFrame] | None = None
        self._curves_cache: tuple[float, dict[str, Any]] | None = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(database=":memory:")
        con.execute(f"SET memory_limit='{self.settings.duckdb_memory_limit}'")
        con.execute(f"SET threads={self.settings.duckdb_threads}")
        if self.settings.duckdb_temp_dir.exists() or self.settings.work_dir.exists():
            self.settings.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)
            con.execute(f"SET temp_directory={_sql_quote(self.settings.duckdb_temp_dir)}")
        return con

    def _artifact_flags(self) -> dict[str, bool]:
        s = self.settings
        return {
            "transactions_parquet": s.transactions_parquet.is_file(),
            "account_features_parquet": s.account_features_parquet.is_file(),
            "flow_features_parquet": s.flow_features_parquet.is_file(),
            "pattern_features_parquet": s.pattern_features_parquet.is_file(),
            "loao_peers_parquet": s.loao_peers_parquet.is_file(),
            "cluster_scores_min2_parquet": s.cluster_scores_min2_parquet.is_file(),
            "cluster_scores_min3_parquet": s.cluster_scores_min3_parquet.is_file(),
            "shared_cp_edges_parquet": s.shared_cp_edges_parquet.is_file(),
            "communities_parquet": s.communities_parquet.is_file(),
            "phase5a_validation_json": s.phase5a_validation_json.is_file(),
        }

    def _latest_completed_run(self) -> dict[str, Any] | None:
        listed = self.store.list_runs(limit=20)
        runs = listed[0] if isinstance(listed, tuple) else listed
        for r in runs:
            if r.get("status") == "completed" and r.get("snapshot_filename"):
                snap = self.settings.runs_dir / str(r["snapshot_filename"])
                if snap.is_file():
                    return {**r, "_snap_path": snap}
        return None

    def _cluster_parquet_for(self, min_shared_cp: int) -> Path:
        if min_shared_cp == 3:
            return self.settings.cluster_scores_min3_parquet
        if min_shared_cp == 2:
            return self.settings.cluster_scores_min2_parquet
        raise ValueError("min_shared_cp must be 2 or 3.")

    def _get_model_and_refs(self, model_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        model_rec = self.store.get_model(model_id)
        if not model_rec:
            return None
        art_name = str(model_rec["manifest"].get("artifact_filename", ""))
        art_path = self.settings.models_dir / art_name
        if not art_name or not art_path.is_file():
            return None
        with self._lock:
            bundle = self._model_cache.get(model_id)
            if bundle is None:
                bundle = joblib.load(art_path)
                self._model_cache[model_id] = bundle
            refs = self._ref_vals_cache.get(model_id)
            if refs is None and self.settings.account_features_parquet.is_file():
                con = self._connect()
                try:
                    ordered = list(bundle["ordered_cols"])
                    cat_set = set(bundle.get("categorical_cols", ()))
                    pq = _sql_quote(self.settings.account_features_parquet)
                    refs = {}
                    for col in ordered:
                        # Compute population median/mode for fallback reference.
                        if col in cat_set:
                            rows = con.execute(
                                f'SELECT "{col}"::VARCHAR AS v, count(*) AS c '
                                f"FROM read_parquet({pq}) "
                                f'WHERE "{col}" IS NOT NULL '
                                f"GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 1"
                            ).fetchall()
                            refs[col] = str(rows[0][0]) if rows else "MISSING"
                        else:
                            row = con.execute(
                                f'SELECT median(TRY_CAST("{col}" AS DOUBLE)) '
                                f"FROM read_parquet({pq})"
                            ).fetchall()[0][0]
                            refs[col] = float(row) if row is not None and np.isfinite(row) else 0.0
                    # Restrict reference stats to cv_oof training accounts when run exists.
                    latest = self._latest_completed_run()
                    if latest is not None:
                        snap = _sql_quote(latest["_snap_path"])
                        tr_refs: dict[str, Any] = {}
                        for col in ordered:
                            if col in cat_set:
                                rows = con.execute(
                                    f'SELECT f."{col}"::VARCHAR AS v, count(*) AS c '
                                    f"FROM read_parquet({pq}) f "
                                    f"JOIN read_parquet({snap}) r USING (account_id) "
                                    f"WHERE r.prediction_source = 'cv_oof' "
                                    f'AND f."{col}" IS NOT NULL '
                                    f"GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 1"
                                ).fetchall()
                                tr_refs[col] = str(rows[0][0]) if rows else refs[col]
                            else:
                                row = con.execute(
                                    f'SELECT median(TRY_CAST(f."{col}" AS DOUBLE)) '
                                    f"FROM read_parquet({pq}) f "
                                    f"JOIN read_parquet({snap}) r USING (account_id) "
                                    f"WHERE r.prediction_source = 'cv_oof'"
                                ).fetchall()[0][0]
                                tr_refs[col] = (
                                    float(row)
                                    if row is not None and np.isfinite(row)
                                    else refs[col]
                                )
                        refs = tr_refs
                    self._ref_vals_cache[model_id] = refs
                finally:
                    con.close()
        return (bundle, refs) if refs is not None else None

    def _get_min3_graph(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Cache the small `min_shared_cp=3` backbone (~90 edges, 51 components)."""
        now = time.monotonic()
        with self._lock:
            if self._min3_graph_cache and (now - self._min3_graph_cache[0]) < 300.0:
                _, e, cm, co, me = self._min3_graph_cache
                return e, cm, co, me
        con = self._connect()
        try:
            con.execute(
                f"CREATE OR REPLACE VIEW transactions AS "
                f"SELECT * FROM read_parquet({_sql_quote(self.settings.transactions_parquet)})"
            )
            edges_df, cp_map_df = build_shared_cp_backbone(
                con, tx_source="transactions", min_shared_cp=3
            )
            comps_df, mems_df = find_connected_components(edges_df, cp_map_df=cp_map_df)
        finally:
            con.close()
        with self._lock:
            self._min3_graph_cache = (now, edges_df, cp_map_df, comps_df, mems_df)
        return edges_df, cp_map_df, comps_df, mems_df

    def _get_min2_memberships(self) -> pd.DataFrame:
        """Cache `min_shared_cp=2` `(account_id, component_id)` from the 47KB edge Parquet."""
        now = time.monotonic()
        with self._lock:
            if self._min2_mem_cache and (now - self._min2_mem_cache[0]) < 300.0:
                return self._min2_mem_cache[1]
        if not self.settings.shared_cp_edges_parquet.is_file():
            return pd.DataFrame(columns=["account_id", "component_id", "degree"])
        con = self._connect()
        try:
            epq = _sql_quote(self.settings.shared_cp_edges_parquet)
            e_df = con.execute(f"SELECT * FROM read_parquet({epq})").df()
        finally:
            con.close()
        _comps, mems = find_connected_components(e_df)
        with self._lock:
            self._min2_mem_cache = (now, mems)
        return mems

    def get_intelligence_overview(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._overview_cache and (now - self._overview_cache[0]) < _OVERVIEW_CACHE_TTL_SEC:
                return self._overview_cache[1]

        flags = self._artifact_flags()
        latest = self._latest_completed_run()
        s = self.settings

        summary: dict[str, Any] = {
            "generated_at": _utc_now(),
            "operating_mode": (
                "NFPC_RESEARCH"
                if (flags["transactions_parquet"] and flags["account_features_parquet"])
                else "SYNTHETIC_DEMONSTRATION"
            ),
            "intelligence_ready": bool(
                flags["flow_features_parquet"]
                and flags["pattern_features_parquet"]
                and flags["loao_peers_parquet"]
                and flags["cluster_scores_min3_parquet"]
            ),
            "artifacts_available": flags,
            "active_run": (
                {
                    "run_id": latest["run_id"],
                    "model_id": latest["model_id"],
                    "model_version": latest["model_version"],
                    "feature_version": latest["feature_version"],
                    "completed_at": latest.get("completed_at"),
                    "total_accounts": int(latest.get("total_accounts", 0)),
                    "train_oof_count": int(latest.get("train_oof_count", 0)),
                    "test_scored_count": int(latest.get("test_scored_count", 0)),
                    "score_display_label": SCORE_DISPLAY_LABEL,
                }
                if latest
                else None
            ),
            "accounts_summary": None,
            "flow_summary": None,
            "pattern_summary": None,
            "peer_anomaly_histogram": [],
            "pass_through_histogram": [],
            "networks_summary": {},
            "limitations": _STANDARD_NET_LIMITATIONS,
        }

        con = self._connect()
        try:
            if flags["flow_features_parquet"]:
                fpq = _sql_quote(s.flow_features_parquet)
                fr = con.execute(
                    f"""
                    SELECT
                        count(*) AS total_accounts,
                        sum(CASE WHEN has_tx = 1 THEN 1 ELSE 0 END) AS active_accounts,
                        sum(CASE WHEN has_tx = 0 THEN 1 ELSE 0 END) AS zero_tx_accounts,
                        sum(CASE WHEN pt_1h_event_cnt > 0 THEN 1 ELSE 0 END) AS pt_1h_accounts,
                        sum(CASE WHEN pass_through_ratio_window >= 0.7 THEN 1 ELSE 0 END)
                            AS high_pt_accounts,
                        sum(gross_inflow_amt) AS total_gross_inflow,
                        sum(gross_outflow_amt) AS total_gross_outflow,
                        sum(reversal_cnt) AS total_reversals,
                        quantile_cont(pass_through_ratio_window, 0.50)
                            FILTER (WHERE has_tx = 1) AS median_pt_ratio,
                        quantile_cont(pass_through_ratio_window, 0.90)
                            FILTER (WHERE has_tx = 1) AS p90_pt_ratio,
                        quantile_cont(holding_time_median_min, 0.50)
                            FILTER (WHERE holding_time_median_min IS NOT NULL)
                            AS median_holding_min,
                        min(first_tx_ts) AS min_ts,
                        max(last_tx_ts) AS max_ts
                    FROM read_parquet({fpq})
                    """
                ).fetchall()[0]
                summary["accounts_summary"] = {
                    "total_analysed": int(fr[0] or 0),
                    "active_accounts": int(fr[1] or 0),
                    "zero_tx_accounts": int(fr[2] or 0),
                    "min_timestamp": str(fr[11]) if fr[11] is not None else None,
                    "max_timestamp": str(fr[12]) if fr[12] is not None else None,
                }
                summary["flow_summary"] = {
                    "accounts_with_1h_passthrough": int(fr[3] or 0),
                    "accounts_with_high_passthrough_70pct": int(fr[4] or 0),
                    "total_gross_inflow_inr": round(float(fr[5] or 0.0), 2),
                    "total_gross_outflow_inr": round(float(fr[6] or 0.0), 2),
                    "total_reversal_rows": int(fr[7] or 0),
                    "median_pass_through_ratio_active": round(float(fr[8] or 0.0), 4),
                    "p90_pass_through_ratio_active": round(float(fr[9] or 0.0), 4),
                    "median_holding_time_min": round(float(fr[10] or 0.0), 2),
                }
                hist_rows = con.execute(
                    f"""
                    SELECT
                        least(floor(coalesce(pass_through_ratio_window, 0.0) * 10)::INT, 9) AS b,
                        count(*) AS c
                    FROM read_parquet({fpq})
                    WHERE has_tx = 1
                    GROUP BY 1 ORDER BY 1
                    """
                ).fetchall()
                hist_map = {int(r[0]): int(r[1]) for r in hist_rows}
                summary["pass_through_histogram"] = [
                    {"bucket": f"{i / 10:.1f}–{(i + 1) / 10:.1f}", "count": hist_map.get(i, 0)}
                    for i in range(10)
                ]

            if flags["pattern_features_parquet"]:
                ppq = _sql_quote(s.pattern_features_parquet)
                pr = con.execute(
                    f"""
                    SELECT
                        sum(CASE WHEN reactivation_count_90d > 0 THEN 1 ELSE 0 END),
                        sum(CASE WHEN band_45k_50k_cnt > 0 THEN 1 ELSE 0 END),
                        sum(CASE WHEN band_45k_50k_share >= 0.25 THEN 1 ELSE 0 END),
                        sum(CASE WHEN same_day_same_cp_multi_debit_cnt > 0 THEN 1 ELSE 0 END),
                        sum(CASE WHEN first_30d_tx_share >= 0.50 THEN 1 ELSE 0 END)
                    FROM read_parquet({ppq})
                    """
                ).fetchall()[0]
                summary["pattern_summary"] = {
                    "accounts_with_90d_reactivation": int(pr[0] or 0),
                    "accounts_with_45k_50k_tx": int(pr[1] or 0),
                    "accounts_with_high_45k_50k_share": int(pr[2] or 0),
                    "accounts_with_same_day_split_proxy": int(pr[3] or 0),
                    "accounts_with_high_first_30d_share": int(pr[4] or 0),
                }

            if flags["loao_peers_parquet"]:
                lpq = _sql_quote(s.loao_peers_parquet)
                z_rows = con.execute(
                    f"""
                    SELECT
                        CASE
                            WHEN distinct_cp_branch_z < -1 THEN '< -1'
                            WHEN distinct_cp_branch_z < 0 THEN '-1 to 0'
                            WHEN distinct_cp_branch_z < 1 THEN '0 to 1'
                            WHEN distinct_cp_branch_z < 2 THEN '1 to 2'
                            WHEN distinct_cp_branch_z < 3 THEN '2 to 3'
                            ELSE '>= 3'
                        END AS bin_label,
                        CASE
                            WHEN distinct_cp_branch_z < -1 THEN 0
                            WHEN distinct_cp_branch_z < 0 THEN 1
                            WHEN distinct_cp_branch_z < 1 THEN 2
                            WHEN distinct_cp_branch_z < 2 THEN 3
                            WHEN distinct_cp_branch_z < 3 THEN 4
                            ELSE 5
                        END AS bin_ord,
                        count(*) AS c
                    FROM read_parquet({lpq})
                    GROUP BY 1, 2 ORDER BY 2
                    """
                ).fetchall()
                summary["peer_anomaly_histogram"] = [
                    {"bucket": str(r[0]), "count": int(r[2])} for r in z_rows
                ]

            for min_cp in (2, 3):
                cpq_path = self._cluster_parquet_for(min_cp)
                if cpq_path.is_file():
                    cpq = _sql_quote(cpq_path)
                    nr = con.execute(
                        f"""
                        SELECT
                            count(*) AS clusters,
                            coalesce(sum(account_count), 0) AS total_accounts_in_clusters,
                            coalesce(max(cluster_priority_score), 0.0) AS max_priority,
                            coalesce(median(cluster_priority_score), 0.0) AS med_priority,
                            sum(CASE WHEN cluster_priority_score >= 0.35 THEN 1 ELSE 0 END)
                                AS high_priority_clusters,
                            sum(CASE WHEN coactive_edge_share_24h > 0 THEN 1 ELSE 0 END)
                                AS coactive_24h_clusters
                        FROM read_parquet({cpq})
                        """
                    ).fetchall()[0]
                    summary["networks_summary"][f"min_shared_cp_{min_cp}"] = {
                        "candidate_clusters": int(nr[0] or 0),
                        "accounts_in_clusters": int(nr[1] or 0),
                        "max_priority_score": round(float(nr[2] or 0.0), 4),
                        "median_priority_score": round(float(nr[3] or 0.0), 4),
                        "high_priority_ge_0_35": int(nr[4] or 0),
                        "clusters_with_24h_coactivity": int(nr[5] or 0),
                    }
        finally:
            con.close()

        if flags["phase5a_validation_json"]:
            try:
                val = json.loads(s.phase5a_validation_json.read_text(encoding="utf-8"))
                summary["validation_freshness"] = {
                    "runtime_sec": (val.get("performance") or {}).get("total_sec"),
                    "peak_rss_mb": (val.get("performance") or {}).get("peak_rss_mb"),
                    "cutoff_causality_ok": (val.get("checks") or {}).get(
                        "cutoff_causality_200_acct_sample_ok"
                    ),
                    "evidence_reproducible": (val.get("checks") or {}).get(
                        "explain_v2_evidence_id_reproducible"
                    ),
                    "min3_perm_p_value": (
                        ((val.get("cluster_risk") or {}).get("min_shared_cp_3") or {})
                        .get("priority_correlation_perm", {})
                        .get("perm_p_value_1000")
                    ),
                    "min3_louvain_ari": (
                        ((val.get("cluster_risk") or {}).get("min_shared_cp_3") or {})
                        .get("louvain_pairwise_ari_mean")
                    ),
                }
            except (OSError, json.JSONDecodeError):
                summary["validation_freshness"] = None

        summary = _clean_json(summary)
        with self._lock:
            self._overview_cache = (now, summary)
        return summary

    def list_networks(
        self,
        *,
        min_shared_cp: int = 3,
        q: str | None = None,
        min_priority: float | None = None,
        split_coverage: str | None = None,
        sort_by: str = "cluster_priority_score",
        sort_dir: str = "desc",
        limit: int = 25,
        offset: int = 0,
    ) -> dict[str, Any]:
        pq_path = self._cluster_parquet_for(min_shared_cp)
        if not pq_path.is_file():
            return {
                "min_shared_cp": min_shared_cp,
                "items": [],
                "total": 0,
                "limit": limit,
                "offset": offset,
                "available": False,
                "note": "Cluster risk artifact not generated yet.",
            }
        sort_col = _NETWORK_SORT_COLS.get(sort_by, "cluster_priority_score")
        direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
        clauses: list[str] = []
        params: list[Any] = []
        if q:
            clauses.append("upper(component_id) LIKE ?")
            params.append(f"%{q.strip().upper()}%")
        if min_priority is not None:
            clauses.append("cluster_priority_score >= ?")
            params.append(float(min_priority))
        if split_coverage:
            clauses.append("split_coverage = ?")
            params.append(str(split_coverage).strip())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        con = self._connect()
        try:
            pq = _sql_quote(pq_path)
            total = int(
                con.execute(
                    f"SELECT count(*) FROM read_parquet({pq}) {where_sql}", params
                ).fetchall()[0][0]
            )
            df = con.execute(
                f"""
                SELECT * FROM read_parquet({pq})
                {where_sql}
                ORDER BY {sort_col} {direction}, component_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).df()
        finally:
            con.close()

        return {
            "min_shared_cp": min_shared_cp,
            "items": _clean_json(df.to_dict(orient="records")),
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
            "available": True,
            "disclaimer": _STANDARD_NET_LIMITATIONS[0],
        }

    def get_network_dossier(
        self, component_id: str, min_shared_cp: int = 3
    ) -> dict[str, Any] | None:
        cid = validate_component_id(component_id)
        pq_path = self._cluster_parquet_for(min_shared_cp)
        if not pq_path.is_file():
            return None

        con = self._connect()
        try:
            df = con.execute(
                f"SELECT * FROM read_parquet({_sql_quote(pq_path)}) WHERE component_id = ?",
                [cid],
            ).df()
        finally:
            con.close()
        if df.empty:
            return None
        cluster_row = _clean_json(df.iloc[0].to_dict())

        # Pull bounded member accounts, edges, and shared CPs.
        members: list[dict[str, Any]] = []
        edges_list: list[dict[str, Any]] = []
        shared_cps: list[str] = []
        latest = self._latest_completed_run()
        snap_path = latest["_snap_path"] if latest else None

        if min_shared_cp == 3 and self.settings.transactions_parquet.is_file():
            e_df, cp_map, _c_df, m_df = self._get_min3_graph()
            c_accts = sorted(
                set(m_df.loc[m_df["component_id"] == cid, "account_id"].astype(str))
            )
            c_set = set(c_accts)
            sub_e = e_df[e_df["account_a"].isin(c_set) & e_df["account_b"].isin(c_set)]
            sub_cp = cp_map[cp_map["account_a"].isin(c_set) & cp_map["account_b"].isin(c_set)]
            shared_cps = sorted(set(sub_cp["counterparty_id"].astype(str)))[:_MAX_SHARED_CP_RETURN]
            edges_list = _clean_json(sub_e.head(200).to_dict(orient="records"))
            members = self._enrich_member_rows(c_accts[:_MAX_MEMBER_RETURN], snap_path)
        elif min_shared_cp == 2 and self.settings.shared_cp_edges_parquet.is_file():
            m2 = self._get_min2_memberships()
            c_accts = sorted(
                set(m2.loc[m2["component_id"] == cid, "account_id"].astype(str))
            )[:_MAX_MEMBER_RETURN]
            if c_accts:
                con = self._connect()
                try:
                    epq = _sql_quote(self.settings.shared_cp_edges_parquet)
                    placeholders = ", ".join("?" for _ in c_accts)
                    e_df = con.execute(
                        f"SELECT account_a, account_b, shared_cp_cnt, jaccard, adamic_adar "
                        f"FROM read_parquet({epq}) "
                        f"WHERE account_a IN ({placeholders}) AND account_b IN ({placeholders}) "
                        f"ORDER BY shared_cp_cnt DESC LIMIT 200",
                        [*c_accts, *c_accts],
                    ).df()
                    edges_list = _clean_json(e_df.to_dict(orient="records"))
                finally:
                    con.close()
            members = self._enrich_member_rows(c_accts, snap_path)

        dossier = build_network_explanation_v2(cluster_row, shared_cp_sample=shared_cps)
        return {
            "component_id": cid,
            "min_shared_cp": min_shared_cp,
            "cluster": cluster_row,
            "members": members,
            "edges": edges_list,
            "shared_counterparties": shared_cps,
            "evidence": dossier,
            "limitations": _STANDARD_NET_LIMITATIONS,
        }

    def _enrich_member_rows(
        self, account_ids: list[str], snap_path: Path | None
    ) -> list[dict[str, Any]]:
        if not account_ids:
            return []
        con = self._connect()
        try:
            ph = ", ".join("?" for _ in account_ids)
            base_df = pd.DataFrame({"account_id": account_ids})
            if self.settings.flow_features_parquet.is_file():
                fpq = _sql_quote(self.settings.flow_features_parquet)
                fdf = con.execute(
                    f"SELECT account_id, total_tx_cnt, distinct_cp_cnt, "
                    f"gross_inflow_amt, gross_outflow_amt, pass_through_ratio_window "
                    f"FROM read_parquet({fpq}) WHERE account_id IN ({ph})",
                    account_ids,
                ).df()
                base_df = base_df.merge(fdf, on="account_id", how="left")
            if snap_path and snap_path.is_file():
                spq = _sql_quote(snap_path)
                sdf = con.execute(
                    f"SELECT account_id, model_score, prediction_source, split_role "
                    f"FROM read_parquet({spq}) WHERE account_id IN ({ph})",
                    account_ids,
                ).df()
                base_df = base_df.merge(sdf, on="account_id", how="left")
        finally:
            con.close()
        return _clean_json(base_df.to_dict(orient="records"))

    def compare_networks(
        self, component_ids: list[str], min_shared_cp: int = 3
    ) -> dict[str, Any]:
        cleaned = [validate_component_id(cid) for cid in component_ids]
        unique_ids = list(dict.fromkeys(cleaned))
        if len(unique_ids) < 2 or len(unique_ids) > _MAX_CLUSTER_COMPARE:
            raise ValueError(
                f"Provide between 2 and {_MAX_CLUSTER_COMPARE} distinct component IDs to compare."
            )
        pq_path = self._cluster_parquet_for(min_shared_cp)
        if not pq_path.is_file():
            raise FileNotFoundError("Cluster risk artifact not available.")

        ph = ", ".join("?" for _ in unique_ids)
        con = self._connect()
        try:
            df = con.execute(
                f"SELECT * FROM read_parquet({_sql_quote(pq_path)}) "
                f"WHERE component_id IN ({ph})",
                unique_ids,
            ).df()
        finally:
            con.close()
        rows = _clean_json(df.to_dict(orient="records"))
        coverages = sorted({str(r.get("split_coverage", "none")) for r in rows})
        mixed_warning = (
            len(coverages) > 1 or "mixed_reported_separately" in coverages
        )
        return {
            "min_shared_cp": min_shared_cp,
            "requested_ids": unique_ids,
            "found_count": len(rows),
            "clusters": rows,
            "split_coverage_values": coverages,
            "mixed_score_population_warning": (
                "Selected clusters contain different prediction_source populations "
                "(cv_oof vs frozen_baseline_v1). Compare member scores strictly within "
                "matching populations — never rank mixed averages together."
                if mixed_warning
                else None
            ),
            "limitations": _STANDARD_NET_LIMITATIONS,
        }

    def get_account_intelligence(
        self, account_id: str, include_occlusion: bool = True
    ) -> dict[str, Any] | None:
        aid = validate_account_id(account_id)
        con = self._connect()
        try:
            feat_row: dict[str, Any] | None = None
            if self.settings.account_features_parquet.is_file():
                apq = _sql_quote(self.settings.account_features_parquet)
                fdf = con.execute(
                    f"SELECT * FROM read_parquet({apq}) WHERE account_id = ?",
                    [aid],
                ).df()
                if fdf.empty:
                    return None
                feat_row = _clean_json(fdf.iloc[0].to_dict())

            flow_row = None
            if self.settings.flow_features_parquet.is_file():
                fpq = _sql_quote(self.settings.flow_features_parquet)
                df = con.execute(
                    f"SELECT * FROM read_parquet({fpq}) WHERE account_id = ?",
                    [aid],
                ).df()
                if not df.empty:
                    flow_row = _clean_json(df.iloc[0].to_dict())

            pat_row = None
            if self.settings.pattern_features_parquet.is_file():
                ppq = _sql_quote(self.settings.pattern_features_parquet)
                df = con.execute(
                    f"SELECT * FROM read_parquet({ppq}) WHERE account_id = ?",
                    [aid],
                ).df()
                if not df.empty:
                    pat_row = _clean_json(df.iloc[0].to_dict())

            peer_row = None
            if self.settings.loao_peers_parquet.is_file():
                df = con.execute(
                    f"SELECT * FROM read_parquet({_sql_quote(self.settings.loao_peers_parquet)}) "
                    f"WHERE account_id = ?",
                    [aid],
                ).df()
                if not df.empty:
                    peer_row = _clean_json(df.iloc[0].to_dict())

            flow_events: list[dict[str, Any]] = []
            if self.settings.transactions_parquet.is_file():
                con.execute(
                    f"CREATE OR REPLACE VIEW transactions AS "
                    f"SELECT * FROM read_parquet({_sql_quote(self.settings.transactions_parquet)})"
                )
                flow_events = extract_flow_evidence_events(
                    con, aid, tx_source="transactions", match_window_hours=24, limit=10
                )

            latest = self._latest_completed_run()
            model_score = None
            pred_source = None
            model_id = None
            split_role = None
            if latest:
                model_id = str(latest["model_id"])
                sr = con.execute(
                    f"SELECT model_score, prediction_source, split_role "
                    f"FROM read_parquet({_sql_quote(latest['_snap_path'])}) "
                    f"WHERE account_id = ?",
                    [aid],
                ).fetchall()
                if sr:
                    model_score = float(sr[0][0])
                    pred_source = str(sr[0][1])
                    split_role = str(sr[0][2])
        finally:
            con.close()

        occlusion = None
        if include_occlusion and feat_row and model_id:
            pair = self._get_model_and_refs(model_id)
            if pair is not None:
                bundle, refs = pair
                occlusion = compute_grouped_occlusion_attribution(bundle, feat_row, refs)

        # Look up cluster memberships cleanly (min3 + min2).
        memberships: dict[str, str | None] = {"min_shared_cp_3": None, "min_shared_cp_2": None}
        if self.settings.transactions_parquet.is_file():
            try:
                _e, _cp, _c, m3 = self._get_min3_graph()
                hit = m3.loc[m3["account_id"] == aid, "component_id"]
                if not hit.empty:
                    memberships["min_shared_cp_3"] = str(hit.iloc[0])
            except Exception:
                memberships["min_shared_cp_3"] = None
        if self.settings.shared_cp_edges_parquet.is_file():
            try:
                m2 = self._get_min2_memberships()
                hit2 = m2.loc[m2["account_id"] == aid, "component_id"]
                if not hit2.empty:
                    memberships["min_shared_cp_2"] = str(hit2.iloc[0])
            except Exception:
                memberships["min_shared_cp_2"] = None

        explanation = build_account_explanation_v2(
            aid,
            feature_row=feat_row,
            flow_row=flow_row,
            pattern_row=pat_row,
            peer_row=peer_row,
            flow_events=flow_events,
            model_score=model_score,
            prediction_source=pred_source,
            model_id=model_id,
            occlusion=occlusion,
        )

        return _clean_json({
            "account_id": aid,
            "model_output": {
                "model_id": model_id,
                "model_score": model_score,
                "prediction_source": pred_source,
                "split_role": split_role,
                "score_display_label": SCORE_DISPLAY_LABEL,
                "calibration_status": "uncalibrated",
            },
            "flow_features": flow_row,
            "pattern_features": pat_row,
            "peer_deviations": peer_row,
            "network_memberships": memberships,
            "occlusion_attribution": occlusion,
            "traceable_flow_events": flow_events,
            "explanation_v2": explanation,
        })

    def get_account_flow(
        self, account_id: str, match_window_hours: int = 24, limit: int = 20
    ) -> dict[str, Any] | None:
        aid = validate_account_id(account_id)
        if not self.settings.transactions_parquet.is_file():
            return None
        con = self._connect()
        try:
            pq = _sql_quote(self.settings.transactions_parquet)
            con.execute(f"CREATE OR REPLACE VIEW transactions AS SELECT * FROM read_parquet({pq})")
            # Check account existence in features or transactions.
            summary_row = None
            if self.settings.flow_features_parquet.is_file():
                fpq = _sql_quote(self.settings.flow_features_parquet)
                df = con.execute(
                    f"SELECT * FROM read_parquet({fpq}) WHERE account_id = ?",
                    [aid],
                ).df()
                if not df.empty:
                    summary_row = _clean_json(df.iloc[0].to_dict())

            monthly = con.execute(
                """
                SELECT
                    strftime(transaction_timestamp, '%Y-%m') AS month,
                    sum(CASE WHEN txn_type = 'C' AND NOT is_reversal THEN amount ELSE 0 END)
                        AS inflow_amt,
                    sum(CASE WHEN txn_type = 'D' AND NOT is_reversal THEN amount ELSE 0 END)
                        AS outflow_amt,
                    count(*) AS tx_cnt,
                    sum(CASE WHEN is_reversal THEN 1 ELSE 0 END) AS reversal_cnt
                FROM transactions
                WHERE account_id = ?
                GROUP BY 1 ORDER BY 1
                LIMIT 120
                """,
                [aid],
            ).df()

            top_in = con.execute(
                """
                SELECT counterparty_id, count(*) AS tx_cnt, sum(amount) AS total_amt
                FROM transactions
                WHERE account_id = ? AND txn_type = 'C' AND NOT is_reversal
                GROUP BY 1 ORDER BY 3 DESC LIMIT 10
                """,
                [aid],
            ).df()
            top_out = con.execute(
                """
                SELECT counterparty_id, count(*) AS tx_cnt, sum(amount) AS total_amt
                FROM transactions
                WHERE account_id = ? AND txn_type = 'D' AND NOT is_reversal
                GROUP BY 1 ORDER BY 3 DESC LIMIT 10
                """,
                [aid],
            ).df()
            events = extract_flow_evidence_events(
                con,
                aid,
                tx_source="transactions",
                match_window_hours=match_window_hours,
                limit=min(max(1, int(limit)), 50),
            )
        finally:
            con.close()

        if summary_row is None and monthly.empty:
            return None
        return _clean_json({
            "account_id": aid,
            "match_window_hours": match_window_hours,
            "flow_summary": summary_row,
            "monthly_cashflow": monthly.to_dict(orient="records"),
            "top_inflow_counterparties": top_in.to_dict(orient="records"),
            "top_outflow_counterparties": top_out.to_dict(orient="records"),
            "proximity_pairs": events,
            "disclaimer": (
                "NFPC records single-entry account ledger events. Matched pairings "
                "reflect temporal/amount proximity only — NOT direct tracing of "
                "identical funds across accounts."
            ),
        })

    def get_account_timeline(
        self, account_id: str, limit: int = 50
    ) -> dict[str, Any] | None:
        aid = validate_account_id(account_id)
        intel = self.get_account_intelligence(aid, include_occlusion=False)
        if intel is None:
            return None

        events: list[dict[str, Any]] = []
        con = self._connect()
        try:
            if self.settings.transactions_parquet.is_file():
                pq = _sql_quote(self.settings.transactions_parquet)
                txs = con.execute(
                    f"""
                    SELECT transaction_id, transaction_timestamp, txn_type, amount,
                           currency, counterparty_id, channel, is_reversal
                    FROM read_parquet({pq})
                    WHERE account_id = ?
                    ORDER BY transaction_timestamp DESC, transaction_id DESC
                    LIMIT ?
                    """,
                    [aid, min(max(1, int(limit)), 100)],
                ).fetchall()
                for r in txs:
                    direction = "Credit" if r[2] == "C" else "Debit"
                    rev_tag = " (Reversal)" if r[7] else ""
                    events.append({
                        "timestamp": str(r[1]),
                        "category": "transaction",
                        "evidence_type": (
                            EvidenceType.DATA_QUALITY_WARNING.value
                            if r[7]
                            else EvidenceType.OBSERVED_FACT.value
                        ),
                        "title": f"{direction}{rev_tag} · {r[4]} {float(r[3]):,.2f}",
                        "detail": f"Counterparty {r[5]} via {r[6]}",
                        "source_tx_ids": [str(r[0])],
                        "provenance": "transactions.parquet",
                    })
        finally:
            con.close()

        for pe in intel.get("traceable_flow_events") or []:
            events.append({
                "timestamp": str(pe["debit_ts"]),
                "category": "flow_proximity",
                "evidence_type": EvidenceType.COMPUTED_INDICATOR.value,
                "title": (
                    f"Pass-through proximity ({pe['holding_time_min']} min gap, "
                    f"{pe['currency']} {float(pe['matched_proxy_amt']):,.2f})"
                ),
                "detail": (
                    f"Prior credit {pe['credit_counterparty_id']} -> debit "
                    f"{pe['debit_counterparty_id']} (proximity only)."
                ),
                "source_tx_ids": [str(pe["credit_tx_id"]), str(pe["debit_tx_id"])],
                "provenance": str(pe["method"]),
            })

        for it in (intel.get("explanation_v2") or {}).get("items") or []:
            if it["evidence_type"] in (
                EvidenceType.MODEL_OUTPUT.value,
                EvidenceType.ANALYTICAL_INTERPRETATION.value,
            ):
                events.append({
                    "timestamp": _utc_now(),
                    "category": "analytical_finding",
                    "evidence_type": it["evidence_type"],
                    "title": it["title"],
                    "detail": it["description"],
                    "source_tx_ids": it.get("source_tx_ids") or [],
                    "provenance": f"{it['method']} ({it['evidence_id']})",
                })

        events.sort(key=lambda e: str(e["timestamp"]), reverse=True)
        return _clean_json({
            "account_id": aid,
            "total_events": len(events),
            "events": events[: min(max(1, int(limit)) + 20, 150)],
        })

    def find_bipartite_path(
        self, start_id: str, end_id: str, max_hops: int = MAX_ALLOWED_HOPS
    ) -> dict[str, Any]:
        s_id = validate_node_id(start_id)
        e_id = validate_node_id(end_id)
        hops = min(max(1, int(max_hops)), MAX_ALLOWED_HOPS)
        con = self._connect()
        try:
            con.execute(
                f"CREATE OR REPLACE VIEW transactions AS "
                f"SELECT * FROM read_parquet({_sql_quote(self.settings.transactions_parquet)})"
            )
            return find_bounded_bipartite_paths(
                con,
                s_id,
                e_id,
                tx_source="transactions",
                max_hops=hops,
                max_nodes=200,
                max_edges=400,
                max_paths=5,
            )
        finally:
            con.close()

    def get_account_heatmap(self, account_id: str) -> dict[str, Any] | None:
        """Compute real day-of-week (0=Sun..6=Sat) x hour (0..23) activity grid."""
        aid = validate_account_id(account_id)
        if not self.settings.transactions_parquet.is_file():
            return None
        con = self._connect()
        try:
            pq = _sql_quote(self.settings.transactions_parquet)
            rows = con.execute(
                f"""
                SELECT
                    extract('dow' FROM transaction_timestamp)::INT AS dow,
                    extract('hour' FROM transaction_timestamp)::INT AS hr,
                    count(*) AS tx_cnt,
                    coalesce(sum(abs_amount), 0.0) AS total_amt
                FROM read_parquet({pq})
                WHERE account_id = ?
                GROUP BY 1, 2
                ORDER BY 1, 2
                """,
                [aid],
            ).fetchall()
        finally:
            con.close()
        cells = [
            {
                "dow": int(r[0]),
                "hour": int(r[1]),
                "tx_cnt": int(r[2]),
                "total_amt": round(float(r[3]), 2),
            }
            for r in rows
        ]
        max_cnt = max((c["tx_cnt"] for c in cells), default=0)
        total_tx = sum(c["tx_cnt"] for c in cells)
        return {
            "account_id": aid,
            "total_transactions": total_tx,
            "max_cell_tx": max_cnt,
            "cells": cells,
            "note": "Observed ledger timestamps grouped by day-of-week (Sun–Sat) and hour (00–23).",
        }

    def get_evaluation_curves(self) -> dict[str, Any]:
        """Compute exact downsampled ROC & PR curves from real `cv_oof` + `train_labels`.

        Strictly aggregate-only: NEVER returns individual account IDs, labels,
        or test-account records. Never reconstructs curves from summary metrics.
        """
        now = time.monotonic()
        with self._lock:
            if self._curves_cache and (now - self._curves_cache[0]) < 300.0:
                return self._curves_cache[1]

        latest = self._latest_completed_run()
        if latest is None or not self.settings.train_labels_csv.is_file():
            return {
                "available": False,
                "reason": "Completed cv_oof snapshot or training labels file unavailable.",
                "roc_points": [],
                "pr_points": [],
            }

        con = self._connect()
        try:
            lbl_pq = _sql_quote(self.settings.train_labels_csv)
            snap_pq = _sql_quote(latest["_snap_path"])
            df = con.execute(
                f"""
                SELECT l.is_mule::INT AS y, r.model_score::DOUBLE AS score
                FROM read_csv_auto({lbl_pq}) l
                JOIN read_parquet({snap_pq}) r ON l.account_id = r.account_id
                WHERE r.prediction_source = 'cv_oof'
                """
            ).df()
        finally:
            con.close()

        if df.empty or df["y"].nunique() < 2:
            return {
                "available": False,
                "reason": "Insufficient training-label classes for ROC/PR curve computation.",
                "roc_points": [],
                "pr_points": [],
            }

        y = df["y"].to_numpy(dtype=int)
        s = np.clip(df["score"].to_numpy(dtype=float), 0.0, 1.0)
        n = len(y)
        pos = int(y.sum())

        fpr, tpr, roc_thr = roc_curve(y, s)
        prec, rec, _pr_thr = precision_recall_curve(y, s)

        # Uniformly downsample preserving endpoints for fast responsive rendering.
        def sample_indices(length: int, max_pts: int = 80) -> np.ndarray:
            if length <= max_pts:
                return np.arange(length)
            return np.unique(np.linspace(0, length - 1, max_pts, dtype=int))

        r_idx = sample_indices(len(fpr), 80)
        p_idx = sample_indices(len(prec), 80)
        roc_points = [
            {
                "fpr": round(float(fpr[i]), 5),
                "tpr": round(float(tpr[i]), 5),
                "threshold": round(float(roc_thr[i]), 4) if np.isfinite(roc_thr[i]) else 1.0,
            }
            for i in r_idx
        ]
        pr_points = [
            {
                "recall": round(float(rec[i]), 5),
                "precision": round(float(prec[i]), 5),
            }
            for i in p_idx
        ]
        pr_points.sort(key=lambda pt: pt["recall"])

        order = np.argsort(-s)
        y_sorted = y[order]
        k1 = max(1, int(round(n * 0.01)))
        k5 = max(1, int(round(n * 0.05)))

        payload = {
            "available": True,
            "model_id": str(latest["model_id"]),
            "run_id": str(latest["run_id"]),
            "evaluation_scope": "cv_oof_training_only",
            "n_accounts": n,
            "n_positives": pos,
            "base_rate": round(pos / n, 6),
            "roc_auc": round(float(roc_auc_score(y, s)), 4),
            "pr_auc": round(float(average_precision_score(y, s)), 4),
            "brier_score_uncalibrated": round(float(brier_score_loss(y, s)), 5),
            "recall_at_1pct": round(float(y_sorted[:k1].sum() / pos), 4),
            "recall_at_5pct": round(float(y_sorted[:k5].sum() / pos), 4),
            "precision_at_1pct": round(float(y_sorted[:k1].sum() / k1), 4),
            "precision_at_5pct": round(float(y_sorted[:k5].sum() / k5), 4),
            "roc_points": roc_points,
            "pr_points": pr_points,
            "note": (
                "Exact curves computed from out-of-fold training scores (cv_oof) only. "
                "No individual labels or test accounts are exposed. Uncalibrated Brier "
                "score is reported for transparency."
            ),
        }
        with self._lock:
            self._curves_cache = (now, payload)
        return payload

    def get_benchmarks_summary(self) -> dict[str, Any]:
        """Return genuine ML baseline comparison + counterparty similarity benchmark."""
        s = self.settings
        baseline_path = s.baseline_results_json
        sim_path = s.intelligence_dir / "counterparty_similarity_benchmark.json"

        models_table: list[dict[str, Any]] = []
        protocol: dict[str, Any] | None = None
        if baseline_path.is_file():
            bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
            protocol = bdata.get("protocol")
            labels_map = {
                "dummy_stratified": ("Dummy Stratified", "Random stratified baseline"),
                "logreg_all_114": ("Logistic Regression (114)", "Linear L2-regularised"),
                "hgb_all_114": ("HistGradientBoosting (All 114)", "Primary frozen model"),
                "hgb_no_balances_108": ("HGB No Balances (108)", "Balance-ablation frozen model"),
            }
            for key, exp in (bdata.get("experiments") or {}).items():
                agg = exp.get("aggregate") or exp.get("aggregate_mean_std") or exp
                disp, role = labels_map.get(key, (key, "Baseline"))
                models_table.append({
                    "model_key": key,
                    "display_name": disp,
                    "role": role,
                    "roc_auc": agg.get("roc_auc"),
                    "pr_auc": agg.get("pr_auc"),
                    "f1": agg.get("f1"),
                    "precision_at_1pct": agg.get("precision_at_1pct"),
                    "recall_at_1pct": agg.get("recall_at_1pct"),
                    "precision_at_5pct": agg.get("precision_at_5pct"),
                    "recall_at_5pct": agg.get("recall_at_5pct"),
                    "confusion_sum": agg.get("confusion_sum"),
                })

        sim_data: dict[str, Any] | None = None
        if sim_path.is_file():
            sim_data = json.loads(sim_path.read_text(encoding="utf-8"))

        pooled_map = (sim_data or {}).get("pooled_oof_by_model") or {}
        ci_map = (sim_data or {}).get("uncertainty_intervals") or {}
        if baseline_path.is_file():
            bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
            for row in models_table:
                k = row["model_key"]
                exp = (bdata.get("experiments") or {}).get(k) or {}
                row["pooled_oof_roc_auc"] = exp.get("pooled_oof_roc_auc")
                row["pooled_oof_pr_auc"] = exp.get("pooled_oof_pr_auc")
                row["pooled_top_240"] = (pooled_map.get(k) or {}).get("pooled_top_240")
                row["roc_auc_ci95"] = (ci_map.get(k) or {}).get("roc_auc_ci95")
                row["pr_auc_ci95"] = (ci_map.get(k) or {}).get("pr_auc_ci95")

        if sim_data is not None:
            rules = sim_data.get("rules_baseline_5fold_cv")
            if rules:
                r_pool = pooled_map.get("rules_heuristic_3") or {}
                models_table.insert(
                    1 if models_table else 0,
                    {
                        "model_key": "rules_heuristic_3",
                        "display_name": "Rules Heuristic (3 signals)",
                        "role": "Unfitted domain rule baseline",
                        "roc_auc": rules.get("roc_auc"),
                        "pr_auc": rules.get("pr_auc"),
                        "f1": rules.get("f1"),
                        "precision_at_1pct": rules.get("precision_at_1pct"),
                        "recall_at_1pct": rules.get("recall_at_1pct"),
                        "precision_at_5pct": rules.get("precision_at_5pct"),
                        "recall_at_5pct": rules.get("recall_at_5pct"),
                        "confusion_sum": None,
                        "pooled_oof_roc_auc": r_pool.get("pooled_oof_roc_auc"),
                        "pooled_oof_pr_auc": r_pool.get("pooled_oof_pr_auc"),
                        "pooled_top_240": r_pool.get("pooled_top_240"),
                        "roc_auc_ci95": (ci_map.get("rules_heuristic_3") or {}).get("roc_auc_ci95"),
                        "pr_auc_ci95": (ci_map.get("rules_heuristic_3") or {}).get("pr_auc_ci95"),
                        "tie_handling": r_pool.get("tie_handling"),
                    },
                )

        disclosures = [
            {
                "topic": "Transductive graph features before CV",
                "finding": (
                    "shared_cp_cnt, two_hop_peer_acct_cnt, and avg/max_cp_acct_degree in "
                    "account_features.parquet were computed across all 40,038 accounts (zero "
                    "labels used, but unlabelled test-account counterparties are visible)."
                ),
            },
            {
                "topic": "LOAO branch peer fallback (99.42%)",
                "finding": (
                    "39,807 / 40,038 accounts fall back from exact branch_code to "
                    "(currency, rural_branch, product_family) under branch_min_peer_size=10 "
                    "because NFPC median branch size is 4 accounts."
                ),
            },
            {
                "topic": "Full-window cutoff & missing IoU intervals",
                "finding": (
                    "train_labels.csv lacks suspicious_start/suspicious_end, so account "
                    "features aggregate the full 2020–2025 window and temporal IoU is unavailable."
                ),
            },
            {
                "topic": "Evaluation denominator & uncalibrated scores",
                "finding": (
                    "Precision/recall/lift are evaluated strictly against the 24,023 training "
                    "accounts (263 labelled mules). HGB outputs are uncalibrated triage scores."
                ),
            },
        ]

        return _clean_json({
            "operating_mode": "REPRODUCIBLE_BENCHMARK",
            "available": bool(models_table or sim_data),
            "protocol": protocol,
            "model_comparison": models_table,
            "counterparty_similarity": sim_data,
            "scientific_validity_disclosures": disclosures,
        })

    def render_network_markdown(self, dossier: dict[str, Any]) -> str:
        c = dossier["cluster"]
        lines = [
            f"# MULEGUARD AI — Candidate Network Report: {dossier['component_id']}",
            "",
            f"- Generated: `{_utc_now()}`",
            f"- Backbone threshold: `min_shared_cp >= {dossier['min_shared_cp']}`",
            f"- Accounts: `{c['account_count']}` | "
            f"Shared Counterparties: `{c['counterparty_count']}` | "
            f"Edges: `{c['edge_count']}`",
            f"- Priority Score (unsupervised triage): `{c['cluster_priority_score']}` "
            f"(raw topology `{c['raw_topology_score']}` × shrinkage `{c['size_shrinkage']}`)",
            f"- Split coverage: `{c['split_coverage']}` | "
            f"`cv_oof` (n={c['oof_member_cnt']}): mean={c['oof_mean_score']} | "
            f"`frozen_baseline_v1` (n={c['frozen_member_cnt']}): mean={c['frozen_mean_score']}",
            "",
            "## Evidence Items (explain_v2)",
            "",
        ]
        for it in (dossier.get("evidence") or {}).get("items") or []:
            lines.append(f"- **[{it['evidence_type']}] {it['title']}** (`{it['evidence_id']}`)")
            lines.append(f"  {it['description']} *(Limitation: {it['limitation']})*")
        lines.extend(["", "## Limitations", ""])
        for lim in dossier.get("limitations") or _STANDARD_NET_LIMITATIONS:
            lines.append(f"- {lim}")
        return "\n".join(lines) + "\n"

    def render_network_csv(self, dossier: dict[str, Any]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "component_id", "account_id", "prediction_source", "model_score_uncalibrated",
            "total_tx_cnt", "distinct_cp_cnt", "pass_through_ratio_window",
        ])
        for m in dossier.get("members") or []:
            writer.writerow([
                csv_safe_cell(dossier["component_id"]),
                csv_safe_cell(m.get("account_id")),
                csv_safe_cell(m.get("prediction_source")),
                csv_safe_cell(m.get("model_score")),
                csv_safe_cell(m.get("total_tx_cnt")),
                csv_safe_cell(m.get("distinct_cp_cnt")),
                csv_safe_cell(m.get("pass_through_ratio_window")),
            ])
        return buf.getvalue()

    def render_account_v2_markdown(self, intel: dict[str, Any]) -> str:
        mo = intel["model_output"]
        lines = [
            f"# MULEGUARD AI — Account Intelligence Report: {intel['account_id']}",
            "",
            f"- Generated: `{_utc_now()}`",
            f"- Model: `{mo.get('model_id')}` | Label: `{mo.get('score_display_label')}`",
            f"- Score: `{mo.get('model_score')}` | Source: `{mo.get('prediction_source')}`",
            "",
            "## Provenance-Tagged Evidence (explain_v2)",
            "",
        ]
        for it in (intel.get("explanation_v2") or {}).get("items") or []:
            lines.append(f"- **[{it['evidence_type']}] {it['title']}** (`{it['evidence_id']}`)")
            lines.append(f"  {it['description']}")
            if it.get("source_tx_ids"):
                lines.append(f"  Source TX IDs: `{', '.join(it['source_tx_ids'][:10])}`")
            lines.append(f"  *Limitation: {it['limitation']}*")
        lines.extend([
            "",
            "## Analytical Limitations",
            "",
            "- Temporal/amount proximity pairing does NOT prove direct transaction-level "
            "tracing of identical funds.",
            "- Model scores are UNCALIBRATED triage outputs, NOT probabilities of guilt.",
        ])
        return "\n".join(lines) + "\n"

    def render_account_v2_csv(self, intel: dict[str, Any]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "evidence_id", "subject_id", "evidence_type", "title", "description",
            "method", "data_source", "source_tx_ids", "limitation",
        ])
        for it in (intel.get("explanation_v2") or {}).get("items") or []:
            writer.writerow([
                csv_safe_cell(it.get("evidence_id")),
                csv_safe_cell(it.get("subject_id")),
                csv_safe_cell(it.get("evidence_type")),
                csv_safe_cell(it.get("title")),
                csv_safe_cell(it.get("description")),
                csv_safe_cell(it.get("method")),
                csv_safe_cell(it.get("data_source")),
                csv_safe_cell(";".join(it.get("source_tx_ids") or [])),
                csv_safe_cell(it.get("limitation")),
            ])
        return buf.getvalue()
