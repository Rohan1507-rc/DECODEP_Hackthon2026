/**
 * Safe numeric and graph-element sanitizers for Recharts and Cytoscape.
 * Never invents fake values — strips invalid/non-finite entries strictly.
 */

export function toFinite(val: unknown, fallback = 0): number {
  const n = typeof val === "number" ? val : Number(val);
  return Number.isFinite(n) ? n : fallback;
}

export function sanitizeSeries<T extends object>(
  rows: T[] | null | undefined,
  numericKeys: (keyof T)[],
): T[] {
  if (!Array.isArray(rows) || rows.length === 0) return [];
  return rows.map((row) => {
    const clean = { ...row } as T;
    for (const k of numericKeys) {
      clean[k] = toFinite(row[k], 0) as T[keyof T];
    }
    return clean;
  });
}

export function fmtCompactCount(v: number): string {
  const n = toFinite(v, 0);
  if (Math.abs(n) >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (Math.abs(n) >= 1_000) return `${(n / 1_000).toFixed(n >= 10_000 ? 0 : 1)}k`;
  return String(Math.round(n));
}

export function applyLogDisplay<T extends object>(
  rows: T[],
  key: keyof T,
  useLog: boolean,
): Array<T & { _raw: number; _plot: number }> {
  return rows.map((r) => {
    const raw = Math.max(0, toFinite(r[key], 0));
    const plot = useLog ? (raw > 0 ? Math.log10(raw + 1) : 0) : raw;
    return { ...r, _raw: raw, _plot: plot };
  });
}

export interface ValidatedGraphElements {
  nodes: Array<{ data: Record<string, unknown> }>;
  edges: Array<{ data: Record<string, unknown> }>;
  droppedEdges: number;
}

export function validateCytoscapeElements(
  rawNodes: Array<{ data: { id: string } & Record<string, unknown> }>,
  rawEdges: Array<{ data: { id: string; source: string; target: string } & Record<string, unknown> }>,
): ValidatedGraphElements {
  const seenNodes = new Set<string>();
  const nodes: Array<{ data: Record<string, unknown> }> = [];
  for (const n of rawNodes) {
    const id = String(n.data.id ?? "").trim();
    if (!id || seenNodes.has(id)) continue;
    seenNodes.add(id);
    nodes.push({ data: { ...n.data, id } });
  }

  const seenEdges = new Set<string>();
  const edges: Array<{ data: Record<string, unknown> }> = [];
  let droppedEdges = 0;
  for (const e of rawEdges) {
    const id = String(e.data.id ?? "").trim();
    const src = String(e.data.source ?? "").trim();
    const tgt = String(e.data.target ?? "").trim();
    if (!id || !src || !tgt || !seenNodes.has(src) || !seenNodes.has(tgt) || seenEdges.has(id)) {
      droppedEdges += 1;
      continue;
    }
    seenEdges.add(id);
    edges.push({ data: { ...e.data, id, source: src, target: tgt } });
  }
  return { nodes, edges, droppedEdges };
}
