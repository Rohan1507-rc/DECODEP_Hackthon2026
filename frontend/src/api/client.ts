import type {
  AccountDossierResponse,
  AccountListResponse,
  CaseRecord,
  CaseStatus,
  DatasetMetadata,
  DatasetValidationResponse,
  HealthResponse,
  InvestigationReportResponse,
  ModelSummary,
  NetworkSubgraphResponse,
  NoteItem,
  OverviewResponse,
  PredictionSource,
  RunRecord,
  TransactionListResponse,
} from "./types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      // Keep generic message
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  overview: () => request<OverviewResponse>("/api/overview"),
  datasetMetadata: () => request<DatasetMetadata>("/api/dataset/metadata"),
  validateDataset: () =>
    request<DatasetValidationResponse>("/api/dataset/validate", { method: "POST" }),
  models: () => request<{ models: ModelSummary[]; total: number }>("/api/models"),
  runs: () => request<{ runs: RunRecord[]; total: number }>("/api/runs?limit=50"),
  runDetail: (runId: string) => request<RunRecord>(`/api/runs/${encodeURIComponent(runId)}`),
  startRun: (modelId: string, datasetId = "nfpc-phase1") =>
    request<RunRecord>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, dataset_id: datasetId }),
    }),
  accounts: (params: {
    predictionSource: PredictionSource;
    q?: string;
    minScore?: string;
    maxScore?: string;
    hasTx?: string;
    caseStatus?: string;
    sortBy?: string;
    sortDir?: "asc" | "desc";
    limit?: number;
    offset?: number;
    runId?: string;
    confirmAuditMode?: boolean;
  }) => {
    const qs = new URLSearchParams();
    qs.set("prediction_source", params.predictionSource);
    if (params.q) qs.set("q", params.q);
    if (params.minScore) qs.set("min_score", params.minScore);
    if (params.maxScore) qs.set("max_score", params.maxScore);
    if (params.hasTx === "true" || params.hasTx === "false") qs.set("has_tx", params.hasTx);
    if (params.caseStatus) qs.set("case_status", params.caseStatus);
    if (params.sortBy) qs.set("sort_by", params.sortBy);
    if (params.sortDir) qs.set("sort_dir", params.sortDir);
    if (params.runId) qs.set("run_id", params.runId);
    if (params.confirmAuditMode) qs.set("confirm_audit_mode", "true");
    qs.set("limit", String(params.limit ?? 25));
    qs.set("offset", String(params.offset ?? 0));
    return request<AccountListResponse>(`/api/accounts?${qs.toString()}`);
  },
  accountDossier: (accountId: string, confirmAuditMode = false) => {
    const qs = confirmAuditMode ? "?confirm_audit_mode=true" : "";
    return request<AccountDossierResponse>(
      `/api/accounts/${encodeURIComponent(accountId)}${qs}`,
    );
  },
  accountTransactions: (params: {
    accountId: string;
    limit?: number;
    offset?: number;
    txnType?: string;
    isReversal?: string;
    sortDir?: "asc" | "desc";
  }) => {
    const qs = new URLSearchParams();
    qs.set("limit", String(params.limit ?? 20));
    qs.set("offset", String(params.offset ?? 0));
    if (params.txnType) qs.set("txn_type", params.txnType);
    if (params.isReversal === "true" || params.isReversal === "false") {
      qs.set("is_reversal", params.isReversal);
    }
    if (params.sortDir) qs.set("sort_dir", params.sortDir);
    return request<TransactionListResponse>(
      `/api/accounts/${encodeURIComponent(params.accountId)}/transactions?${qs.toString()}`,
    );
  },
  updateCase: (accountId: string, status: CaseStatus, analystTag?: string) =>
    request<CaseRecord>(`/api/accounts/${encodeURIComponent(accountId)}/case`, {
      method: "PATCH",
      body: JSON.stringify({ status, analyst_tag: analystTag ?? null }),
    }),
  addNote: (accountId: string, body: string, author = "investigator") =>
    request<NoteItem>(`/api/accounts/${encodeURIComponent(accountId)}/notes`, {
      method: "POST",
      body: JSON.stringify({ body, author }),
    }),
  subgraph: (params: {
    seeds: string[];
    hops: 1 | 2;
    maxNodes: number;
    maxEdges: number;
  }) => {
    const qs = new URLSearchParams();
    qs.set("seed", params.seeds.join(","));
    qs.set("hops", String(params.hops));
    qs.set("max_nodes", String(Math.min(params.maxNodes, 250)));
    qs.set("max_edges", String(Math.min(params.maxEdges, 400)));
    return request<NetworkSubgraphResponse>(`/api/network/subgraph?${qs.toString()}`);
  },
  report: (accountId: string) =>
    request<InvestigationReportResponse>(`/api/reports/${encodeURIComponent(accountId)}`),
  exportReportUrl: (accountId: string, format: "md" | "json" | "csv") =>
    `/api/reports/${encodeURIComponent(accountId)}/export?format=${format}`,
};
