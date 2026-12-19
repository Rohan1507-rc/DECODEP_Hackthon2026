import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

// jsdom lacks 2D canvas; stub Cytoscape renderer to verify NetworkExplorer wiring & limits.
vi.mock("cytoscape", () => ({
  default: vi.fn(() => ({
    on: vi.fn(),
    destroy: vi.fn(),
  })),
}));

const mockFetch = vi.fn();

const MOCK_HEALTH = {
  status: "ok",
  service: "muleguard-api",
  version: "0.1.0",
  environment: "local",
  sqlite_ready: true,
  parquet_ready: true,
  features_ready: true,
  models_registered: 2,
  security_notice: "Local only.",
};

const MOCK_DATASET = {
  dataset_id: "nfpc-phase1",
  display_name: "National Fraud Prevention Challenge — Phase 1",
  source_alias: "nfpc-phase1 / parquet-cache",
  currency: "INR",
  transaction_count: 7424845,
  account_count: 40038,
  active_account_count: 39605,
  zero_tx_account_count: 433,
  counterparty_count: 101837,
  train_account_count: 24023,
  test_account_count: 16015,
  min_timestamp: "2020-07-01 00:10:03",
  max_timestamp: "2025-07-11 12:00:00",
  sha256_transactions: "abc123",
  sha256_features: "def456",
  validation_status: "verified",
  processing_status: "ready",
  updated_at: "2026-12-19T15:00:00+00:00",
};

const MOCK_RUN = {
  run_id: "run_test123456",
  dataset_id: "nfpc-phase1",
  model_id: "hgb_all_114_v1",
  model_version: "1.0.0",
  feature_version: "nfpc_duckdb_v1",
  dataset_sha256: "c78d502376c92b12",
  status: "completed",
  progress_pct: 100,
  total_accounts: 40038,
  train_oof_count: 24023,
  test_scored_count: 16015,
  zero_tx_count: 433,
  error_message: null,
  started_at: "2026-12-19T15:00:00+00:00",
  completed_at: "2026-12-19T15:00:02+00:00",
  score_display_label: "MODEL SCORE (UNCALIBRATED)",
  snapshot_available: true,
};

const MOCK_DOSSIER = {
  account_id: "ACCT_000845",
  customer_id: "CUST_000845",
  currency: "INR",
  run_id: MOCK_RUN.run_id,
  model_id: "hgb_all_114_v1",
  model_version: "1.0.0",
  feature_version: "nfpc_duckdb_v1",
  dataset_fingerprint: "c78d502376c92b12",
  model_score: 0.9997,
  score_display_label: "MODEL SCORE (UNCALIBRATED)",
  prediction_source: "frozen_baseline_v1",
  prediction_timestamp: "2026-12-19T15:00:02+00:00",
  split_role: "UNLABELLED TEST ACCOUNT",
  has_tx: true,
  summary: {
    tx_cnt: 61,
    gross_credit_inr: 250000,
    gross_debit_inr: 240000,
    distinct_cp_cnt: 36,
    two_hop_peer_acct_cnt: 80,
    reversal_cnt: 1,
    reversal_share: 0.016,
  },
  customer_context: {},
  feature_comparisons: [
    {
      feature: "distinct_cp_cnt",
      label: "Distinct Counterparties",
      group: "Network",
      value: 36,
      population_median: 10,
      population_p90: 30,
      unit: "CPs",
      fact_type: "measured",
    },
  ],
  evidence: [
    {
      title: "High distinct counterparty count",
      detail: "Measured 36 CPs vs population median 10 CPs (90th pct: 30 CPs).",
      fact_type: "measured",
      severity: "elevated",
    },
    {
      title: "Review note: High distinct counterparty count",
      detail: "Can occur in legitimate merchants or fan-in/fan-out conduits.",
      fact_type: "interpretation",
      severity: "info",
    },
  ],
  monthly_activity: [
    { month: "2024-06", tx_count: 10, gross_credit_inr: 50000, gross_debit_inr: 45000, reversal_count: 0 },
  ],
  top_counterparties: [
    {
      counterparty_id: "CP_001234",
      txn_count: 5,
      credit_count: 2,
      debit_count: 3,
      gross_credit_inr: 10000,
      gross_debit_inr: 15000,
      reversal_count: 0,
      shared_account_count: 4,
      direction: "bidirectional",
    },
  ],
  case: { account_id: "ACCT_000845", status: "open", analyst_tag: null, updated_at: null },
  notes: [],
  limitations: ["Model scores are UNCALIBRATED ranking outputs."],
};

function jsonResp(body: unknown, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  });
}

describe("MULEGUARD AI Dashboard Workflows", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", mockFetch);
    mockFetch.mockReset();
    mockFetch.mockImplementation((url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      if (url.startsWith("/api/health")) return jsonResp(MOCK_HEALTH);
      if (url.startsWith("/api/overview")) {
        return jsonResp({
          dataset: MOCK_DATASET,
          models_available: 2,
          latest_run: MOCK_RUN,
          recent_runs: [MOCK_RUN],
          score_histogram_frozen: [{ bucket: "0.0–0.1", low: 0, high: 0.1, count: 15000 }],
          score_histogram_oof: [{ bucket: "0.0–0.1", low: 0, high: 0.1, count: 23000 }],
          activity_buckets: [{ tier: "0 txns", accounts: 433 }],
          yearly_tx_volume: [{ year: "2024", tx_count: 2999060 }],
          score_display_label: "MODEL SCORE (UNCALIBRATED)",
          disclaimer: "Dataset counts reflect observed NFPC Phase 1 records.",
        });
      }
      if (url.startsWith("/api/models")) {
        return jsonResp({
          total: 1,
          models: [
            {
              model_id: "hgb_all_114_v1",
              model_version: "1.0.0",
              display_name: "HGB Baseline (All 114 Features)",
              algorithm: "HistGradientBoostingClassifier",
              feature_version: "nfpc_duckdb_v1",
              feature_list_sha256: "fff",
              n_numeric_features: 99,
              n_categorical_features: 15,
              n_total_features: 114,
              is_default: true,
              score_display_label: "MODEL SCORE (UNCALIBRATED)",
              calibration_status: "uncalibrated",
              calibration_warning: "Uncalibrated",
              artifact_present: true,
              train_account_count: 24023,
              train_positive_count: 263,
              trained_at: "2026-12-19T15:00:00+00:00",
              cv_roc_auc_mean: 0.9001,
              cv_roc_auc_std: 0.0205,
              cv_pr_auc_mean: 0.5954,
              cv_pr_auc_std: 0.0442,
              cv_f1_mean: 0.6162,
              notes: "Primary baseline.",
            },
          ],
        });
      }
      if (url === "/api/runs" && method === "POST") {
        return jsonResp({ ...MOCK_RUN, run_id: "run_new789" }, 202);
      }
      if (url.startsWith("/api/runs")) {
        return jsonResp({ total: 1, runs: [MOCK_RUN] });
      }
      if (url.startsWith("/api/accounts?")) {
        const isOof = url.includes("prediction_source=cv_oof");
        return jsonResp({
          run_id: MOCK_RUN.run_id,
          model_id: "hgb_all_114_v1",
          prediction_source_filter: isOof ? "cv_oof" : "frozen_baseline_v1",
          score_display_label: "MODEL SCORE (UNCALIBRATED)",
          total: 1,
          limit: 25,
          offset: 0,
          items: [
            {
              account_id: isOof ? "ACCT_044172" : "ACCT_000845",
              model_score: 0.9997,
              score_display_label: "MODEL SCORE (UNCALIBRATED)",
              prediction_source: isOof ? "cv_oof" : "frozen_baseline_v1",
              split_role: isOof
                ? "TRAINING / EVALUATION REFERENCE"
                : "UNLABELLED TEST ACCOUNT",
              rank: 1,
              has_tx: true,
              tx_cnt: 61,
              distinct_cp_cnt: 36,
              gross_credit_inr: 250000,
              gross_debit_inr: 240000,
              reversal_cnt: 1,
              shared_cp_cnt: 30,
              two_hop_peer_acct_cnt: 80,
              case_status: "open",
            },
          ],
        });
      }
      if (url.includes("/case") && method === "PATCH") {
        return jsonResp({
          account_id: "ACCT_000845",
          status: "escalated",
          analyst_tag: null,
          updated_at: "2026-12-19T16:00:00+00:00",
        });
      }
      if (url.includes("/notes") && method === "POST") {
        return jsonResp(
          {
            note_id: 1,
            account_id: "ACCT_000845",
            author: "investigator",
            body: "Verified unusual burst.",
            created_at: "2026-12-19T16:01:00+00:00",
          },
          201,
        );
      }
      if (url.includes("/transactions?")) {
        return jsonResp({
          account_id: "ACCT_000845",
          currency: "INR",
          total: 1,
          limit: 15,
          offset: 0,
          items: [
            {
              transaction_id: "TXN_1",
              transaction_timestamp: "2024-06-01 10:00:00",
              txn_type: "C",
              amount: -500,
              signed_amount: -500,
              is_reversal: true,
              currency: "INR",
              channel: "UPC",
              mcc_code: 5651,
              counterparty_id: "CP_001234",
            },
          ],
        });
      }
      if (url.startsWith("/api/accounts/ACCT_000845")) return jsonResp(MOCK_DOSSIER);
      if (url.startsWith("/api/network/subgraph")) {
        return jsonResp({
          seeds: ["ACCT_000845"],
          hops: url.includes("hops=1") ? 1 : 2,
          max_nodes: 100,
          max_edges: 200,
          truncated: false,
          nodes: [],
          edges: [],
          disclaimer: "Bounded bipartite subgraph.",
        });
      }
      if (url.startsWith("/api/reports/ACCT_000845")) {
        return jsonResp({
          generated_at: "2026-12-19T16:02:00+00:00",
          account_id: "ACCT_000845",
          dataset_id: "nfpc-phase1",
          run_id: MOCK_RUN.run_id,
          model_id: "hgb_all_114_v1",
          model_version: "1.0.0",
          feature_version: "nfpc_duckdb_v1",
          dataset_fingerprint: "c78d502376c92b12",
          model_score: 0.9997,
          score_display_label: "MODEL SCORE (UNCALIBRATED)",
          prediction_source: "frozen_baseline_v1",
          split_role: "UNLABELLED TEST ACCOUNT",
          case: MOCK_DOSSIER.case,
          summary: MOCK_DOSSIER.summary,
          feature_comparisons: MOCK_DOSSIER.feature_comparisons,
          evidence: MOCK_DOSSIER.evidence,
          top_counterparties: MOCK_DOSSIER.top_counterparties,
          recent_transactions: [],
          notes: [],
          limitations: MOCK_DOSSIER.limitations,
        });
      }
      if (url === "/api/dataset/validate" && method === "POST") {
        return jsonResp({
          dataset_id: "nfpc-phase1",
          validation_status: "verified",
          checks: { tx_rows: 7424845, cp_account_overlap: 0 },
          checked_at: "2026-12-19T16:03:00+00:00",
        });
      }
      if (url.startsWith("/api/dataset/metadata")) return jsonResp(MOCK_DATASET);
      return jsonResp({});
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("separates prediction sources and gates audit labels behind explicit banner", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByText("74,24,845")).toBeInTheDocument(), { timeout: 5000 });

    fireEvent.click(screen.getByRole("button", { name: "Suspicious Accounts" }));
    await waitFor(() => expect(screen.getByText("ACCT_000845")).toBeInTheDocument());
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining("prediction_source=frozen_baseline_v1"),
      expect.anything(),
    );

    fireEvent.click(screen.getByRole("button", { name: /Training \/ Eval Reference/i }));
    await waitFor(() => expect(screen.getByText("ACCT_044172")).toBeInTheDocument());
    expect(screen.queryByText(/AUDIT REFERENCE — NOT A MODEL PREDICTION/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByLabelText(/Show Audit Reference Labels/i));
    await waitFor(() => {
      expect(screen.getByText(/AUDIT REFERENCE — NOT A MODEL PREDICTION/i)).toBeInTheDocument();
    });
  });

  it("starts an inference-only run and surfaces 409 conflict cleanly", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Detection Centre" }));
    await waitFor(() => expect(screen.getByText("0.9001 ± 0.0205")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Start Detection Run/i }));
    await waitFor(() => {
      expect(screen.getByText(/run_new789 completed/i)).toBeInTheDocument();
    });

    // Simulate backend 409 conflict response.
    mockFetch.mockImplementationOnce(() =>
      jsonResp({ detail: "Another detection run is already in progress." }, 409),
    );
    fireEvent.click(screen.getByRole("button", { name: /Start Detection Run/i }));
    await waitFor(() => {
      expect(screen.getByText(/already in progress/i)).toBeInTheDocument();
    });
  });

  it("handles account case status updates and investigator notes with fact/interpretation tags", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Account Investigation" }));
    await waitFor(() => expect(screen.getByText("High distinct counterparty count")).toBeInTheDocument());
    expect(screen.getByText("Measured Fact")).toBeInTheDocument();
    expect(screen.getByText("Interpretation")).toBeInTheDocument();
    expect(screen.getByText("REV")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Case Status"), { target: { value: "escalated" } });
    await waitFor(() => expect(screen.getByText(/Case status updated to "escalated"/i)).toBeInTheDocument());

    fireEvent.change(screen.getByPlaceholderText(/Record factual observations/i), {
      target: { value: "Verified unusual burst." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add Note" }));
    await waitFor(() => expect(screen.getByText("Verified unusual burst.")).toBeInTheDocument());
  });

  it("clamps network limits to <=250 nodes and <=400 edges and toggles 1-hop vs 2-hop", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Network Explorer" }));
    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith(
        expect.stringContaining("/api/network/subgraph?seed=ACCT_000845&hops=2&max_nodes=100&max_edges=200"),
        expect.anything(),
      );
    });

    fireEvent.change(screen.getByLabelText(/Max Nodes/i), { target: { value: "999" } });
    fireEvent.change(screen.getByLabelText(/Max Edges/i), { target: { value: "999" } });
    fireEvent.click(screen.getByRole("button", { name: "1-hop" }));
    await waitFor(() => {
      expect(mockFetch).toHaveBeenCalledWith(
        expect.stringContaining("hops=1&max_nodes=250&max_edges=400"),
        expect.anything(),
      );
    });
  });

  it("renders report export links and dataset validation without local paths", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Investigation Reports" }));
    await waitFor(() => {
      expect(screen.getByText(/Evidence-Based Investigation Dossier/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("link", { name: /Markdown/i })).toHaveAttribute(
      "href",
      "/api/reports/ACCT_000845/export?format=md",
    );
    expect(screen.getByRole("link", { name: /JSON/i })).toHaveAttribute(
      "href",
      "/api/reports/ACCT_000845/export?format=json",
    );
    expect(screen.getByRole("link", { name: /CSV/i })).toHaveAttribute(
      "href",
      "/api/reports/ACCT_000845/export?format=csv",
    );
    expect(screen.getByText(/UNCALIBRATED ranking outputs/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Dataset Management" }));
    await waitFor(() => {
      expect(screen.getByText("nfpc-phase1 / parquet-cache")).toBeInTheDocument();
    });
    expect(document.body.textContent).not.toMatch(/[CD]:\\/);
    fireEvent.click(screen.getByRole("button", { name: /Re-run Integrity Check/i }));
    await waitFor(() => {
      expect(screen.getByText(/Latest Integrity Check \(VERIFIED\)/i)).toBeInTheDocument();
    });
  });
});
