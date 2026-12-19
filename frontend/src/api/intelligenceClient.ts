import { ApiError } from "./client";
import type {
  AccountFlowResponse,
  AccountHeatmapResponse,
  AccountIntelligenceResponse,
  AccountTimelineResponse,
  BenchmarksSummaryResponse,
  BipartitePathResponse,
  CaseHistoryResponse,
  EvaluationCurvesResponse,
  IntelligenceOverview,
  NetworkCompareResponse,
  NetworkDossierResponse,
  NetworkListResponse,
} from "./intelligenceTypes";

async function req<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      // Keep fallback message
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const intelligenceApi = {
  overview: () => req<IntelligenceOverview>("/api/intelligence/overview"),
  networks: (params: {
    minSharedCp: 2 | 3;
    q?: string;
    sortBy?: string;
    sortDir?: "asc" | "desc";
    limit?: number;
    offset?: number;
  }) => {
    const qs = new URLSearchParams();
    qs.set("min_shared_cp", String(params.minSharedCp));
    if (params.q) qs.set("q", params.q);
    if (params.sortBy) qs.set("sort_by", params.sortBy);
    if (params.sortDir) qs.set("sort_dir", params.sortDir);
    qs.set("limit", String(params.limit ?? 20));
    qs.set("offset", String(params.offset ?? 0));
    return req<NetworkListResponse>(`/api/intelligence/networks?${qs.toString()}`);
  },
  networkDossier: (componentId: string, minSharedCp: 2 | 3) =>
    req<NetworkDossierResponse>(
      `/api/intelligence/networks/${encodeURIComponent(componentId)}?min_shared_cp=${minSharedCp}`,
    ),
  compareNetworks: (componentIds: string[], minSharedCp: 2 | 3) =>
    req<NetworkCompareResponse>(
      `/api/intelligence/networks/compare?component_ids=${encodeURIComponent(
        componentIds.join(","),
      )}&min_shared_cp=${minSharedCp}`,
    ),
  networkExportUrl: (componentId: string, minSharedCp: 2 | 3, format: "md" | "json" | "csv") =>
    `/api/intelligence/networks/${encodeURIComponent(
      componentId,
    )}/export?min_shared_cp=${minSharedCp}&format=${format}`,
  accountIntelligence: (accountId: string, includeOcclusion = true) =>
    req<AccountIntelligenceResponse>(
      `/api/intelligence/accounts/${encodeURIComponent(
        accountId,
      )}?include_occlusion=${includeOcclusion ? "true" : "false"}`,
    ),
  accountFlow: (accountId: string, matchWindowHours = 24, limit = 20) =>
    req<AccountFlowResponse>(
      `/api/intelligence/accounts/${encodeURIComponent(
        accountId,
      )}/flow?match_window_hours=${matchWindowHours}&limit=${limit}`,
    ),
  accountTimeline: (accountId: string, limit = 50) =>
    req<AccountTimelineResponse>(
      `/api/intelligence/accounts/${encodeURIComponent(accountId)}/timeline?limit=${limit}`,
    ),
  accountExportUrl: (accountId: string, format: "md" | "json" | "csv") =>
    `/api/intelligence/accounts/${encodeURIComponent(accountId)}/export?format=${format}`,
  bipartitePath: (startId: string, endId: string, maxHops = 4) =>
    req<BipartitePathResponse>(
      `/api/intelligence/path?start_id=${encodeURIComponent(
        startId,
      )}&end_id=${encodeURIComponent(endId)}&max_hops=${maxHops}`,
    ),
  accountHeatmap: (accountId: string) =>
    req<AccountHeatmapResponse>(
      `/api/intelligence/accounts/${encodeURIComponent(accountId)}/heatmap`,
    ),
  evaluationCurves: () => req<EvaluationCurvesResponse>("/api/intelligence/evaluation/curves"),
  benchmarks: () => req<BenchmarksSummaryResponse>("/api/intelligence/benchmarks"),
  caseHistory: (accountId: string) =>
    req<CaseHistoryResponse>(
      `/api/accounts/${encodeURIComponent(accountId)}/case-history`,
    ),
};
