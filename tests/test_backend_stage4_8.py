"""Integration tests for Phase 4 Stages 4–8 backend endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.reports import csv_safe_cell
from tests.test_backend_stage2_3 import _build_stage2_3_env


def test_overview_accounts_dossier_transactions_and_network(tmp_path: Path) -> None:
    cfg = _build_stage2_3_env(tmp_path)
    app = create_app(settings=cfg, run_async_jobs=False)
    with TestClient(app) as client:
        # Execute a real inference-only run first.
        run_resp = client.post("/api/runs", json={"model_id": "hgb_all_114_v1"})
        assert run_resp.status_code == 202
        run_id = run_resp.json()["run_id"]

        # Overview returns real counts and separate histograms (never local paths).
        ov = client.get("/api/overview")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["dataset"]["transaction_count"] == 7
        assert ov_data["dataset"]["account_count"] == 4
        assert ov_data["latest_run"]["run_id"] == run_id
        assert len(ov_data["score_histogram_frozen"]) == 10
        assert len(ov_data["score_histogram_oof"]) == 10
        assert str(tmp_path) not in ov.text

        # Default accounts list uses frozen_baseline_v1 ONLY (no silent mixing with cv_oof).
        te_list = client.get("/api/accounts")
        assert te_list.status_code == 200
        te_json = te_list.json()
        assert te_json["prediction_source_filter"] == "frozen_baseline_v1"
        assert te_json["total"] == 1
        assert te_json["items"][0]["account_id"] == "ACCT_004"
        assert te_json["items"][0]["audit_is_mule"] is None

        # Explicit cv_oof list returns training accounts; labels hidden unless opted in.
        tr_list = client.get("/api/accounts?prediction_source=cv_oof&sort_by=model_score")
        assert tr_list.status_code == 200
        tr_json = tr_list.json()
        assert tr_json["total"] == 3
        assert all(i["prediction_source"] == "cv_oof" for i in tr_json["items"])
        assert all(i["audit_is_mule"] is None for i in tr_json["items"])

        tr_audit = client.get("/api/accounts?prediction_source=cv_oof&confirm_audit_mode=true")
        assert tr_audit.status_code == 200
        by_id = {i["account_id"]: i for i in tr_audit.json()["items"]}
        assert by_id["ACCT_001"]["audit_is_mule"] == 1
        assert "AUDIT REFERENCE" in by_id["ACCT_001"]["audit_warning"].upper()

        # Test accounts NEVER reveal labels even if confirm_audit_mode=true is passed.
        te_audit = client.get(
            "/api/accounts?prediction_source=frozen_baseline_v1&confirm_audit_mode=true"
        ).json()
        assert te_audit["items"][0]["audit_is_mule"] is None

        # Account dossier: measured facts, monthly activity, counterparties, zero leaky cols.
        dos = client.get("/api/accounts/ACCT_001")
        assert dos.status_code == 200
        dj = dos.json()
        assert dj["account_id"] == "ACCT_001"
        assert dj["prediction_source"] == "cv_oof"
        assert dj["model_score"] == pytest.approx(0.9123)
        assert "freeze_date" not in dos.text
        assert "alert_reason" not in dos.text
        assert len(dj["feature_comparisons"]) > 5
        assert len(dj["top_counterparties"]) == 2
        assert len(dj["monthly_activity"]) == 2

        # Zero-transaction account dossier & ledger work cleanly.
        z_dos = client.get("/api/accounts/ACCT_003")
        assert z_dos.status_code == 200
        assert z_dos.json()["has_tx"] is False
        z_tx = client.get("/api/accounts/ACCT_003/transactions")
        assert z_tx.status_code == 200
        assert z_tx.json()["total"] == 0

        # Transactions ledger preserves negative reversal rows.
        tx_resp = client.get("/api/accounts/ACCT_001/transactions?is_reversal=true")
        assert tx_resp.status_code == 200
        assert tx_resp.json()["total"] == 1
        assert tx_resp.json()["items"][0]["amount"] == pytest.approx(-1000.0)
        assert tx_resp.json()["items"][0]["is_reversal"] is True

        # Invalid account_id & missing account.
        assert client.get("/api/accounts/bad_id").status_code == 422
        assert client.get("/api/accounts/ACCT_999999").status_code == 404

        # Network subgraph enforces bipartite types, 1-hop vs 2-hop, and caps.
        net1 = client.get("/api/network/subgraph?seed=ACCT_001&hops=1")
        assert net1.status_code == 200
        n1_nodes = {n["id"]: n["node_type"] for n in net1.json()["nodes"]}
        assert n1_nodes["ACCT_001"] == "account"
        assert n1_nodes["CP_SHARED"] == "counterparty"
        assert "ACCT_002" not in n1_nodes

        net2 = client.get("/api/network/subgraph?seed=ACCT_001&hops=2")
        assert net2.status_code == 200
        n2_nodes = {n["id"]: n["node_type"] for n in net2.json()["nodes"]}
        assert n2_nodes["ACCT_002"] == "account"
        assert "ACCT_004" not in n2_nodes

        assert client.get("/api/network/subgraph?seed=ACCT_001&max_nodes=300").status_code == 422
        assert client.get("/api/network/subgraph?seed=ACCT_001&max_edges=500").status_code == 422
        assert client.get("/api/network/subgraph?seed=CP_SHARED").status_code == 422

        # Case status update + investigator note persistence.
        patch = client.patch(
            "/api/accounts/ACCT_001/case",
            json={"status": "under_review", "analyst_tag": "tier-1"},
        )
        assert patch.status_code == 200
        assert patch.json()["status"] == "under_review"

        note = client.post(
            "/api/accounts/ACCT_001/notes",
            json={"body": "=SUM(1,2) suspicious pattern check", "author": "lead_analyst"},
        )
        assert note.status_code == 201

        # Filter accounts by case_status.
        filtered = client.get("/api/accounts?prediction_source=cv_oof&case_status=under_review")
        assert filtered.status_code == 200
        assert [i["account_id"] for i in filtered.json()["items"]] == ["ACCT_001"]

        # Investigation report JSON, Markdown, and formula-safe CSV export.
        rep = client.get("/api/reports/ACCT_001")
        assert rep.status_code == 200
        assert len(rep.json()["notes"]) == 1
        assert len(rep.json()["limitations"]) >= 3

        md = client.get("/api/reports/ACCT_001/export?format=md")
        assert md.status_code == 200
        assert "ACCT_001" in md.text
        assert "MODEL SCORE (UNCALIBRATED)" in md.text

        csv_resp = client.get("/api/reports/ACCT_001/export?format=csv")
        assert csv_resp.status_code == 200
        # Formula injection prefix '=' must be neutralized with leading single quote.
        assert "'=SUM(1,2)" in csv_resp.text

        # Dataset re-validation check.
        val = client.post("/api/dataset/validate")
        assert val.status_code == 200
        assert val.json()["validation_status"] == "verified"
        assert val.json()["checks"]["cp_account_overlap"] == 0

        # Structured evidence summary + insufficient_evidence status workflow.
        ev_sum = rep.json()["evidence_summary"]
        assert isinstance(ev_sum["positive_risk_evidence"], list)
        assert isinstance(ev_sum["counter_evidence"], list)
        assert isinstance(ev_sum["missing_or_insufficient_evidence"], list)
        assert len(ev_sum["missing_or_insufficient_evidence"]) >= 1
        assert "Positive Risk Evidence" in md.text
        assert "Counter-Evidence" in md.text
        assert "Missing or Insufficient Evidence" in md.text

        upd2 = client.patch(
            "/api/accounts/ACCT_001/case",
            json={"status": "insufficient_evidence", "analyst_tag": "qa"},
        )
        assert upd2.status_code == 200
        assert upd2.json()["status"] == "insufficient_evidence"


def test_csv_safe_cell() -> None:
    assert csv_safe_cell("=cmd()") == "'=cmd()"
    assert csv_safe_cell("+1+1") == "'+1+1"
    assert csv_safe_cell("-100") == "'-100"
    assert csv_safe_cell("@foo") == "'@foo"
    assert csv_safe_cell("normal") == "normal"
    assert csv_safe_cell(None) == ""
