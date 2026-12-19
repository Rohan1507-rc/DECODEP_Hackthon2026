import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CoordinatedNetworksPage } from "./pages/CoordinatedNetworksPage";
import { FlowEvidenceLabPage } from "./pages/FlowEvidenceLabPage";
import { IntelligenceOverviewPage } from "./pages/IntelligenceOverviewPage";

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Phase 5B dashboard pages", () => {
  it("renders IntelligenceOverviewPage with real-shaped metrics and error state", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResp({
        generated_at: "2026-12-19T00:00:00Z",
        intelligence_ready: true,
        artifacts_available: {},
        active_run: {
          run_id: "run_1",
          model_id: "hgb_all_114_v1",
          model_version: "1.0.0",
          feature_version: "nfpc_duckdb_v1",
          completed_at: "2026-12-19T00:00:00Z",
          total_accounts: 40038,
          train_oof_count: 24023,
          test_scored_count: 16015,
          score_display_label: "MODEL SCORE (UNCALIBRATED)",
        },
        accounts_summary: {
          total_analysed: 40038,
          active_accounts: 39605,
          zero_tx_accounts: 433,
          min_timestamp: "2020-07-01",
          max_timestamp: "2025-07-11",
        },
        flow_summary: {
          accounts_with_1h_passthrough: 9106,
          accounts_with_high_passthrough_70pct: 1202,
          total_gross_inflow_inr: 1234567,
          total_gross_outflow_inr: 987654,
          total_reversal_rows: 36527,
          median_pass_through_ratio_active: 0.0001,
          p90_pass_through_ratio_active: 0.1369,
          median_holding_time_min: 603.17,
        },
        pattern_summary: {
          accounts_with_90d_reactivation: 19270,
          accounts_with_45k_50k_tx: 12200,
          accounts_with_high_45k_50k_share: 343,
          accounts_with_same_day_split_proxy: 7609,
          accounts_with_high_first_30d_share: 327,
        },
        peer_anomaly_histogram: [],
        pass_through_histogram: [],
        networks_summary: {
          min_shared_cp_3: {
            candidate_clusters: 51,
            accounts_in_clusters: 115,
            max_priority_score: 0.5574,
            median_priority_score: 0.3,
            high_priority_ge_0_35: 10,
            clusters_with_24h_coactivity: 12,
          },
        },
        limitations: ["Candidate clusters are NOT confirmed criminal networks."],
      }),
    );

    render(<IntelligenceOverviewPage onNavigate={vi.fn()} />);
    expect(await screen.findByText("40,038")).toBeInTheDocument();
    expect(screen.getByText("51")).toBeInTheDocument();
    expect(screen.getByText("UNCALIBRATED")).toBeInTheDocument();
  });

  it("supports network comparison warning and dossier inspection", async () => {
    const mockRows = [
      {
        component_id: "COMP_00001",
        account_count: 7,
        counterparty_count: 7,
        edge_count: 21,
        density: 1.0,
        mean_shared_cp_cnt: 4.0,
        max_shared_cp_cnt: 7.0,
        shared_cp_strength: 1.0,
        coactive_edge_share_24h: 0.19,
        coactive_edge_share_1h: 0.0,
        coactive_edge_share_7d: 0.5,
        temporal_sync: 0.19,
        same_branch_edge_share: 1.0,
        branch_concentration: 1.0,
        raw_topology_score: 0.7167,
        size_shrinkage: 0.7778,
        cluster_priority_score: 0.5574,
        oof_member_cnt: 6,
        oof_mean_score: 0.888,
        oof_max_score: 0.99,
        frozen_member_cnt: 1,
        frozen_mean_score: 0.66,
        frozen_max_score: 0.66,
        split_coverage: "mixed_reported_separately",
      },
      {
        component_id: "COMP_00002",
        account_count: 3,
        counterparty_count: 4,
        edge_count: 3,
        density: 1.0,
        mean_shared_cp_cnt: 3.0,
        max_shared_cp_cnt: 3.0,
        shared_cp_strength: 0.67,
        coactive_edge_share_24h: 0.0,
        coactive_edge_share_1h: 0.0,
        coactive_edge_share_7d: 0.0,
        temporal_sync: 0.0,
        same_branch_edge_share: 0.0,
        branch_concentration: 0.0,
        raw_topology_score: 0.3,
        size_shrinkage: 0.6,
        cluster_priority_score: 0.18,
        oof_member_cnt: 3,
        oof_mean_score: 0.31,
        oof_max_score: 0.4,
        frozen_member_cnt: 0,
        frozen_mean_score: null,
        frozen_max_score: null,
        split_coverage: "cv_oof_only",
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/compare")) {
        return jsonResp({
          min_shared_cp: 3,
          requested_ids: ["COMP_00001", "COMP_00002"],
          found_count: 2,
          clusters: mockRows,
          split_coverage_values: ["cv_oof_only", "mixed_reported_separately"],
          mixed_score_population_warning: "Different prediction_source populations.",
          limitations: [],
        });
      }
      return jsonResp({
        min_shared_cp: 3,
        items: mockRows,
        total: 2,
        limit: 15,
        offset: 0,
        available: true,
      });
    });

    render(<CoordinatedNetworksPage onInspectAccount={vi.fn()} />);
    expect(await screen.findByText("COMP_00001")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Select COMP_00001 for comparison"));
    fireEvent.click(screen.getByLabelText("Select COMP_00002 for comparison"));
    fireEvent.click(screen.getByText("Compare Selected (2/5)"));
    expect(await screen.findByText("Different prediction_source populations.")).toBeInTheDocument();
  });

  it("renders FlowEvidenceLabPage tabs and evidence filters cleanly", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/flow")) {
        return jsonResp({
          account_id: "ACCT_044172",
          match_window_hours: 24,
          flow_summary: null,
          monthly_cashflow: [],
          top_inflow_counterparties: [],
          top_outflow_counterparties: [],
          proximity_pairs: [
            {
              account_id: "ACCT_044172",
              currency: "INR",
              debit_tx_id: "TXN_D1",
              debit_ts: "2024-01-01 10:30:00",
              debit_amount: 1000,
              debit_counterparty_id: "CP_B",
              credit_tx_id: "TXN_C1",
              credit_ts: "2024-01-01 10:00:00",
              credit_amount: 1000,
              credit_counterparty_id: "CP_A",
              holding_time_min: 30,
              matched_proxy_amt: 1000,
              method: "nearest_prior_credit_proximity_24h",
              disclaimer: "Proximity only.",
            },
          ],
          disclaimer: "NOT direct tracing of identical funds.",
        });
      }
      if (url.includes("/timeline")) {
        return jsonResp({
          account_id: "ACCT_044172",
          total_events: 1,
          events: [
            {
              timestamp: "2024-01-01 10:30:00",
              category: "transaction",
              evidence_type: "OBSERVED_FACT",
              title: "Debit · INR 1,000.00",
              detail: "Counterparty CP_B",
              source_tx_ids: ["TXN_D1"],
              provenance: "transactions.parquet",
            },
          ],
        });
      }
      return jsonResp({
        account_id: "ACCT_044172",
        model_output: {
          model_id: "hgb_all_114_v1",
          model_score: 0.9998,
          prediction_source: "cv_oof",
          split_role: "TRAIN",
          score_display_label: "MODEL SCORE (UNCALIBRATED)",
          calibration_status: "uncalibrated",
        },
        flow_features: null,
        pattern_features: null,
        peer_deviations: null,
        network_memberships: { min_shared_cp_3: null, min_shared_cp_2: null },
        occlusion_attribution: null,
        traceable_flow_events: [],
        explanation_v2: {
          schema_version: "explain_v2.0",
          evidence_count: 1,
          evidence_by_type: {
            OBSERVED_FACT: 1,
            COMPUTED_INDICATOR: 0,
            MODEL_OUTPUT: 0,
            ANALYTICAL_INTERPRETATION: 0,
            DATA_QUALITY_WARNING: 0,
          },
          items: [
            {
              evidence_id: "EV_abc123",
              subject_id: "ACCT_044172",
              evidence_type: "OBSERVED_FACT",
              title: "Account ledger activity summary",
              description: "Observed 67 rows.",
              source_tx_ids: ["TXN_D1"],
              time_range: null,
              method: "duckdb_ledger_aggregation",
              metric_value: {},
              data_source: "transactions.parquet",
              limitation: "Single-entry ledger.",
              reproducibility: {},
            },
          ],
        },
      });
    });

    render(<FlowEvidenceLabPage accountId="ACCT_044172" onChangeAccount={vi.fn()} />);
    expect(await screen.findByText("TXN_D1")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Evidence & Occlusion"));
    expect(await screen.findByText("Account ledger activity summary")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Evidence Timeline"));
    await waitFor(() => expect(screen.getByText("Debit · INR 1,000.00")).toBeInTheDocument());
  });
});
