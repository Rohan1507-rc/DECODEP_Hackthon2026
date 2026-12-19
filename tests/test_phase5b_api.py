"""Integration & security tests for Phase 5B Intelligence APIs."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aml.nfpc_cluster_risk import (
    build_shared_cp_backbone,
    compute_temporal_coactivity,
    find_connected_components,
    score_clusters,
)
from aml.nfpc_flow import build_flow_features
from aml.nfpc_patterns import build_pattern_features, compute_account_loao_peers
from backend.intelligence import validate_account_id, validate_component_id, validate_node_id
from backend.main import create_app
from tests.test_backend_stage2_3 import _build_stage2_3_env


def _attach_phase5a_artifacts(cfg) -> None:
    """Populate Phase 5A Parquet artifacts inside a self-contained tmp_path env."""
    cfg.intelligence_dir.mkdir(parents=True, exist_ok=True)
    cfg.network_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    try:
        tx_pq = cfg.transactions_parquet.as_posix().replace("'", "''")
        con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{tx_pq}')")
        accts_csv = (cfg.raw_dir / "accounts.csv").as_posix().replace("'", "''")
        con.execute(
            f"""
            CREATE VIEW accounts_safe AS
            SELECT
                account_id,
                TRY_CAST(account_opening_date AS DATE) AS account_opening_date,
                branch_code,
                product_family,
                rural_branch,
                'INR' AS currency
            FROM read_csv_auto('{accts_csv}')
            """
        )
        flow_df = build_flow_features(
            con,
            tx_source="transactions",
            accounts_view="accounts_safe",
            out_parquet=cfg.flow_features_parquet,
        )
        pat_df = build_pattern_features(
            con,
            tx_source="transactions",
            accounts_view="accounts_safe",
            out_parquet=cfg.pattern_features_parquet,
        )
        peer_in = pat_df.merge(
            flow_df[["account_id", "currency", "gross_inflow_amt", "pass_through_ratio_window"]],
            on="account_id",
            how="left",
        )
        peer_df = compute_account_loao_peers(
            peer_in, fit_account_ids={"ACCT_001", "ACCT_002", "ACCT_003"}, min_peer_size=2,
            branch_min_peer_size=2,
        )
        con.register("_p", peer_df)
        con.execute(
            f"COPY _p TO '{cfg.loao_peers_parquet.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.unregister("_p")

        # Build synthetic min_shared_cp=2/3 tables matching real schema
        sample_clusters = pd.DataFrame([
            {
                "component_id": "COMP_00001",
                "account_count": 2,
                "counterparty_count": 3,
                "edge_count": 1,
                "density": 1.0,
                "mean_shared_cp_cnt": 3.0,
                "max_shared_cp_cnt": 3.0,
                "shared_cp_strength": 0.6667,
                "coactive_edge_share_24h": 1.0,
                "coactive_edge_share_1h": 0.5,
                "coactive_edge_share_7d": 1.0,
                "temporal_sync": 1.0,
                "same_branch_edge_share": 1.0,
                "branch_concentration": 1.0,
                "has_branch_info": True,
                "has_coactivity_info": True,
                "raw_topology_score": 0.85,
                "size_shrinkage": 0.5,
                "cluster_priority_score": 0.425,
                "oof_member_cnt": 2,
                "oof_mean_score": 0.81,
                "oof_max_score": 0.92,
                "frozen_member_cnt": 0,
                "frozen_mean_score": None,
                "frozen_max_score": None,
                "split_coverage": "cv_oof_only",
                "score_disclaimer": "Candidate only.",
            },
            {
                "component_id": "COMP_00002",
                "account_count": 2,
                "counterparty_count": 3,
                "edge_count": 1,
                "density": 1.0,
                "mean_shared_cp_cnt": 3.0,
                "max_shared_cp_cnt": 3.0,
                "shared_cp_strength": 0.6667,
                "coactive_edge_share_24h": 0.0,
                "coactive_edge_share_1h": 0.0,
                "coactive_edge_share_7d": 0.0,
                "temporal_sync": 0.0,
                "same_branch_edge_share": 0.0,
                "branch_concentration": 0.0,
                "has_branch_info": True,
                "has_coactivity_info": True,
                "raw_topology_score": 0.3,
                "size_shrinkage": 0.5,
                "cluster_priority_score": 0.15,
                "oof_member_cnt": 1,
                "oof_mean_score": 0.25,
                "oof_max_score": 0.25,
                "frozen_member_cnt": 1,
                "frozen_mean_score": 0.45,
                "frozen_max_score": 0.45,
                "split_coverage": "mixed_reported_separately",
                "score_disclaimer": "Candidate only.",
            },
        ])
        for target in (cfg.cluster_scores_min3_parquet, cfg.cluster_scores_min2_parquet):
            con.register("_c", sample_clusters)
            con.execute(f"COPY _c TO '{target.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            con.unregister("_c")

        # Also exercise real backbone builder to keep coverage faithful
        edges, cp_map = build_shared_cp_backbone(
            con, min_shared_cp=1, accounts_view="accounts_safe"
        )
        _ = compute_temporal_coactivity(con, cp_map, windows_hours=(1, 24))
        _comps, mems = find_connected_components(edges, cp_map_df=cp_map)
        _ = score_clusters(_comps, mems, edges)
        con.register("_m", mems)
        con.execute(
            f"COPY _m TO '{cfg.components_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        con.unregister("_m")
    finally:
        con.close()


def test_identifiers_reject_injection_and_traversal() -> None:
    with pytest.raises(ValueError):
        validate_account_id("../etc/passwd")
    with pytest.raises(ValueError):
        validate_account_id("ACCT_001; DROP TABLE users")
    with pytest.raises(ValueError):
        validate_component_id("COMP_001' OR '1'='1")
    with pytest.raises(ValueError):
        validate_node_id("BAD_ID")
    assert validate_account_id("ACCT_000123") == "ACCT_000123"
    assert validate_node_id("CP_99") == "CP_99"
    assert validate_component_id("COMP_00001") == "COMP_00001"


def test_phase5b_endpoints_end_to_end_and_security(tmp_path: Path) -> None:
    cfg = _build_stage2_3_env(tmp_path)
    _attach_phase5a_artifacts(cfg)
    app = create_app(settings=cfg, run_async_jobs=False)

    with TestClient(app) as client:
        # Execute real inference run first so snapshots exist
        run_resp = client.post("/api/runs", json={"model_id": "hgb_all_114_v1"})
        assert run_resp.status_code == 202

        # 1. Overview (no local Windows path leakage)
        ov = client.get("/api/intelligence/overview")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["intelligence_ready"] is True
        assert ov_data["accounts_summary"]["total_analysed"] == 4
        assert ov_data["accounts_summary"]["zero_tx_accounts"] == 1
        assert str(tmp_path) not in ov.text
        assert ov.headers.get("X-Request-ID")

        # 2. Networks listing + pagination + validation
        nl = client.get("/api/intelligence/networks?min_shared_cp=3&limit=1&offset=0")
        assert nl.status_code == 200
        assert nl.json()["total"] == 2
        assert len(nl.json()["items"]) == 1
        assert client.get("/api/intelligence/networks?min_shared_cp=99").status_code == 422
        assert client.get("/api/intelligence/networks?limit=500").status_code == 422

        # 3. Network comparison warns when score populations differ
        cmp_r = client.get(
            "/api/intelligence/networks/compare?component_ids=COMP_00001,COMP_00002&min_shared_cp=3"
        )
        assert cmp_r.status_code == 200
        cmp_data = cmp_r.json()
        assert cmp_data["found_count"] == 2
        assert cmp_data["mixed_score_population_warning"] is not None
        assert (
            client.get("/api/intelligence/networks/compare?component_ids=COMP_00001").status_code
            == 400
        )

        # 4. Network dossier + export (md/json/csv)
        nd = client.get("/api/intelligence/networks/COMP_00001?min_shared_cp=3")
        assert nd.status_code == 200
        assert nd.json()["evidence"]["evidence_count"] == 4
        assert client.get("/api/intelligence/networks/COMP_99999").status_code == 404
        assert client.get("/api/intelligence/networks/BAD").status_code == 400
        for fmt in ("md", "json", "csv"):
            exp = client.get(f"/api/intelligence/networks/COMP_00001/export?format={fmt}")
            assert exp.status_code == 200
            assert "attachment;" in exp.headers.get("Content-Disposition", "")

        # 5. Account intelligence, occlusion, evidence filter, flow, timeline, exports
        ai = client.get("/api/intelligence/accounts/ACCT_001")
        assert ai.status_code == 200
        ai_data = ai.json()
        assert ai_data["model_output"]["score_display_label"] == "MODEL SCORE (UNCALIBRATED)"
        assert ai_data["model_output"]["prediction_source"] == "cv_oof"
        assert ai_data["explanation_v2"]["evidence_count"] >= 4
        assert ai_data["occlusion_attribution"] is not None

        # Zero-tx account handled cleanly
        az = client.get("/api/intelligence/accounts/ACCT_003")
        assert az.status_code == 200
        assert az.json()["explanation_v2"]["evidence_by_type"]["DATA_QUALITY_WARNING"] >= 1

        # Evidence filter
        ev = client.get(
            "/api/intelligence/accounts/ACCT_001/evidence?evidence_type=MODEL_OUTPUT"
        )
        assert ev.status_code == 200
        assert all(it["evidence_type"] == "MODEL_OUTPUT" for it in ev.json()["items"])

        # Flow & timeline
        fl = client.get("/api/intelligence/accounts/ACCT_001/flow?match_window_hours=24&limit=10")
        assert fl.status_code == 200
        assert "NOT direct tracing" in fl.json()["disclaimer"]
        tl = client.get("/api/intelligence/accounts/ACCT_001/timeline?limit=20")
        assert tl.status_code == 200
        assert tl.json()["total_events"] >= 1

        # Account exports
        for fmt in ("md", "json", "csv"):
            r = client.get(f"/api/intelligence/accounts/ACCT_001/export?format={fmt}")
            assert r.status_code == 200
            assert "attachment;" in r.headers.get("Content-Disposition", "")

        # 6. Bounded bipartite path finder & validation
        bp = client.get("/api/intelligence/path?start_id=ACCT_001&end_id=ACCT_001&max_hops=2")
        assert bp.status_code == 200
        assert bp.json()["shortest_hops"] == 0
        assert (
            client.get("/api/intelligence/path?start_id=ACCT_001&end_id=ACCT_002&max_hops=9")
            .status_code
            == 422
        )
        assert (
            client.get("/api/intelligence/path?start_id=BAD_NODE&end_id=ACCT_002&max_hops=2")
            .status_code
            == 400
        )

        # 7. SQLi / traversal on account endpoints
        assert client.get("/api/intelligence/accounts/ACCT_001;DROP").status_code == 400
        assert client.get("/api/intelligence/accounts/ACCT_999999").status_code == 404

        # 8. Account Day x Hour heatmap & exact ROC/PR evaluation curves
        hm = client.get("/api/intelligence/accounts/ACCT_001/heatmap")
        assert hm.status_code == 200
        assert hm.json()["total_transactions"] >= 1
        assert client.get("/api/intelligence/accounts/BAD/heatmap").status_code == 400

        cv = client.get("/api/intelligence/evaluation/curves")
        assert cv.status_code == 200
        assert "roc_points" in cv.json()
        assert "pr_points" in cv.json()

        # 9. Case activity history (status update + note + export) & benchmarks
        assert (
            client.patch("/api/accounts/ACCT_001/case", json={"status": "under_review"}).status_code
            == 200
        )
        assert (
            client.post(
                "/api/accounts/ACCT_001/notes", json={"body": "Verified pass-through."}
            ).status_code
            == 201
        )
        assert client.get("/api/reports/ACCT_001/export?format=md").status_code == 200
        ch = client.get("/api/accounts/ACCT_001/case-history")
        assert ch.status_code == 200
        ev_types = [e["event_type"] for e in ch.json()["events"]]
        assert "CASE_STATUS_UPDATED" in ev_types
        assert "ANALYST_NOTE_ADDED" in ev_types
        assert "REPORT_EXPORTED" in ev_types

        bm = client.get("/api/intelligence/benchmarks")
        assert bm.status_code == 200
        assert len(bm.json()["scientific_validity_disclosures"]) == 4
