import { useCallback, useEffect, useRef, useState } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, RotateCcw, Search, ZoomIn, ZoomOut } from "lucide-react";
import { api } from "../api/client";
import type { NetworkEdge, NetworkNode, NetworkSubgraphResponse } from "../api/types";
import { GlossaryTip } from "../components/GlossaryTip";
import { Card, ErrorBlock, LoadingBlock, ScoreBadge, SourceBadge } from "../components/ui";
import { validateCytoscapeElements } from "../utils/chartData";
import { fmtInr, fmtInt } from "../utils/format";

export function NetworkExplorerPage({
  initialSeed,
  onInspectAccount,
}: {
  initialSeed: string;
  onInspectAccount: (accountId: string) => void;
}) {
  const [seedInput, setSeedInput] = useState(initialSeed || "ACCT_000845");
  const [activeSeeds, setActiveSeeds] = useState<string[]>([initialSeed || "ACCT_000845"]);
  const [hops, setHops] = useState<1 | 2>(2);
  const [maxNodes, setMaxNodes] = useState(100);
  const [maxEdges, setMaxEdges] = useState(200);
  const [showLabels, setShowLabels] = useState(true);
  const [findNode, setFindNode] = useState("");

  const [graph, setGraph] = useState<NetworkSubgraphResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [selectedNode, setSelectedNode] = useState<NetworkNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<NetworkEdge | null>(null);
  const [droppedEdges, setDroppedEdges] = useState(0);

  const cyContainerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (initialSeed) {
      setSeedInput(initialSeed);
      setActiveSeeds([initialSeed]);
    }
  }, [initialSeed]);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    setError(null);
    setSelectedNode(null);
    setSelectedEdge(null);
    setHovered(null);
    try {
      const res = await api.subgraph({
        seeds: activeSeeds,
        hops,
        maxNodes: Math.min(maxNodes, 250),
        maxEdges: Math.min(maxEdges, 400),
      });
      setGraph(res);
    } catch (err) {
      setGraph(null);
      setError(err instanceof Error ? err.message : "Failed to extract subgraph.");
    } finally {
      setLoading(false);
    }
  }, [activeSeeds, hops, maxNodes, maxEdges]);

  useEffect(() => {
    void loadGraph();
  }, [loadGraph]);

  // Keep `cyContainerRef` ALWAYS mounted (loading overlay sits on top) so
  // Cytoscape never attaches to a null/unmounted div after seed/hop switches.
  useEffect(() => {
    const container = cyContainerRef.current;
    if (!container) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    if (!graph || graph.nodes.length === 0) {
      setDroppedEdges(0);
      return;
    }

    const rawNodes = graph.nodes.map((n) => ({
      data: {
        id: n.id,
        label: n.label,
        node_type: n.node_type,
        is_seed: n.is_seed ? "yes" : "no",
        score: n.model_score ?? -1,
        degree: n.degree_in_view,
      },
    }));
    const rawEdges = graph.edges.map((e) => ({
      data: {
        id: e.id,
        source: e.source,
        target: e.target,
        label: `${e.txn_count} tx`,
        direction: e.direction,
        txn_count: e.txn_count,
      },
    }));

    const { nodes, edges, droppedEdges: dropped } = validateCytoscapeElements(rawNodes, rawEdges);
    setDroppedEdges(dropped);

    const autoLabels = showLabels && nodes.length <= 120;

    const cy = cytoscape({
      container,
      elements: [...nodes, ...edges],
      style: [
        {
          selector: "node[node_type = 'account']",
          style: {
            shape: "ellipse",
            "background-color": "#315EFB",
            color: "#171923",
            label: autoLabels ? "data(label)" : "",
            "font-size": 9,
            "font-family": "ui-monospace, monospace",
            "text-valign": "bottom",
            "text-margin-y": 4,
            width: 24,
            height: 24,
            "border-width": 2,
            "border-color": "#FFFFFF",
          },
        },
        {
          selector: "node[is_seed = 'yes']",
          style: {
            "background-color": "#BE123C",
            width: 32,
            height: 32,
            "border-width": 3,
            "border-color": "#FFF1F2",
            label: "data(label)",
            "font-weight": "bold",
          },
        },
        {
          selector: "node[node_type = 'counterparty']",
          style: {
            shape: "round-rectangle",
            "background-color": "#E5E7EB",
            "border-color": "#64748B",
            "border-width": 1.5,
            color: "#334155",
            label: autoLabels ? "data(label)" : "",
            "font-size": 8,
            "font-family": "ui-monospace, monospace",
            "text-valign": "bottom",
            "text-margin-y": 3,
            width: 17,
            height: 17,
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.4,
            "line-color": "#B0B7C3",
            "target-arrow-color": "#64748B",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 0.75,
          },
        },
        {
          selector: "edge[direction = 'bidirectional']",
          style: {
            "source-arrow-shape": "triangle",
            "source-arrow-color": "#64748B",
            "line-color": "#315EFB",
            width: 1.8,
          },
        },
        {
          selector: ".dimmed",
          style: { opacity: 0.18 },
        },
        {
          selector: ":selected",
          style: {
            "border-color": "#171923",
            "border-width": 3,
            "line-color": "#171923",
            label: "data(label)",
          },
        },
      ],
      layout: {
        name: nodes.length <= 16 ? "concentric" : "cose",
        animate: false,
        padding: 32,
        idealEdgeLength: () => 82,
        nodeRepulsion: () => 6500,
      },
      wheelSensitivity: 0.25,
      minZoom: 0.25,
      maxZoom: 3.5,
    });

    cy.on("tap", "node", (evt) => {
      const id = String(evt.target.id());
      const node = graph.nodes.find((n) => n.id === id) ?? null;
      setSelectedNode(node);
      setSelectedEdge(null);
    });
    cy.on("tap", "edge", (evt) => {
      const id = String(evt.target.id());
      const edge = graph.edges.find((e) => e.id === id) ?? null;
      setSelectedEdge(edge);
      setSelectedNode(null);
    });
    cy.on("mouseover", "node", (evt) => {
      const d = evt.target.data();
      setHovered(`${d.node_type.toUpperCase()} · ${d.id} · degree ${d.degree}`);
    });
    cy.on("mouseout", "node", () => setHovered(null));
    cy.on("mouseover", "edge", (evt) => {
      const d = evt.target.data();
      setHovered(`${d.source} ↔ ${d.target} · ${d.label} (${d.direction})`);
    });
    cy.on("mouseout", "edge", () => setHovered(null));

    cy.fit(undefined, 28);
    cyRef.current = cy;

    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            cy.resize();
          })
        : null;
    ro?.observe(container);

    return () => {
      ro?.disconnect();
      cy.destroy();
      cyRef.current = null;
    };
  }, [graph, showLabels]);

  // Highlight matching nodes when typing in in-graph finder.
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const term = findNode.trim().toUpperCase();
    cy.elements().removeClass("dimmed");
    if (!term) return;
    const matches = cy.nodes().filter((n) => String(n.id()).toUpperCase().includes(term));
    if (matches.length === 0) return;
    cy.elements().addClass("dimmed");
    matches.removeClass("dimmed");
    matches.closedNeighborhood().removeClass("dimmed");
  }, [findNode]);

  return (
    <div className="space-y-4">
      <div className="rounded-md border border-[#C7D2FE] bg-[#EEF2FF] px-4 py-2.5 text-xs text-[#315EFB]">
        Explore real bipartite relationships strictly between bank accounts (
        <span className="mono">ACCT_*</span>) and external/pseudo counterparties (
        <span className="mono">CP_*</span>). <GlossaryTip id="bipartite" /> Counterparty IDs are
        never treated as account IDs.
      </div>

      <Card className="p-4">
        <div className="flex flex-wrap items-end gap-3">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const seeds = seedInput
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean)
                .slice(0, 5);
              if (seeds.length > 0) setActiveSeeds(seeds);
            }}
            className="min-w-[240px] flex-1"
          >
            <label
              htmlFor="seed-input"
              className="block text-[11px] font-medium uppercase tracking-wide text-[#697386]"
            >
              Seed Account(s) (1–5, comma-separated)
            </label>
            <div className="mt-1 flex gap-2">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#8792A2]" />
                <input
                  id="seed-input"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="mono w-full rounded border border-[#D5DBE4] bg-white py-1.5 pl-8 pr-3 text-xs focus:border-[#315EFB] focus:outline-none"
                />
              </div>
              <button
                type="submit"
                className="rounded bg-[#315EFB] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#2448D8]"
              >
                Explore
              </button>
            </div>
          </form>

          <div>
            <label className="block text-[11px] font-medium uppercase tracking-wide text-[#697386]">
              Hops
            </label>
            <div className="mt-1 inline-flex rounded border border-[#D5DBE4] bg-[#F8F9FB] p-0.5">
              {([1, 2] as const).map((h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setHops(h)}
                  className={`rounded px-2.5 py-1 text-xs font-medium ${
                    hops === h ? "bg-white text-[#315EFB]" : "text-[#697386]"
                  }`}
                >
                  {h}-hop
                </button>
              ))}
            </div>
          </div>

          <div>
            <label
              htmlFor="max-nodes"
              className="block text-[11px] font-medium uppercase tracking-wide text-[#697386]"
            >
              Max Nodes (≤250)
            </label>
            <input
              id="max-nodes"
              type="number"
              min={10}
              max={250}
              value={maxNodes}
              onChange={(e) =>
                setMaxNodes(Math.min(250, Math.max(10, Number(e.target.value) || 100)))
              }
              className="mono mt-1 w-24 rounded border border-[#D5DBE4] bg-white px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label
              htmlFor="max-edges"
              className="block text-[11px] font-medium uppercase tracking-wide text-[#697386]"
            >
              Max Edges (≤400)
            </label>
            <input
              id="max-edges"
              type="number"
              min={10}
              max={400}
              value={maxEdges}
              onChange={(e) =>
                setMaxEdges(Math.min(400, Math.max(10, Number(e.target.value) || 200)))
              }
              className="mono mt-1 w-24 rounded border border-[#D5DBE4] bg-white px-2.5 py-1.5 text-xs"
            />
          </div>
        </div>
      </Card>

      {error && <ErrorBlock message={error} onRetry={loadGraph} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <Card className="relative overflow-hidden lg:col-span-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E8EBF0] bg-[#F8F9FB] px-3 py-2 text-xs text-[#697386]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#BE123C]" /> Seed
                Account
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#315EFB]" /> Account
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-xs border border-[#64748B] bg-[#E5E7EB]" />{" "}
                Counterparty (CP_*)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-4 bg-[#315EFB]" /> Bidirectional
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <input
                type="text"
                value={findNode}
                onChange={(e) => setFindNode(e.target.value)}
                placeholder="Highlight node…"
                aria-label="Highlight node in graph"
                className="mono w-32 rounded border border-[#D5DBE4] bg-white px-2 py-0.5 text-[11px]"
              />
              <button
                type="button"
                onClick={() => setShowLabels((s) => !s)}
                className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                  showLabels
                    ? "border-[#315EFB] bg-[#EEF2FF] text-[#315EFB]"
                    : "border-[#D5DBE4] bg-white text-[#697386]"
                }`}
              >
                Labels
              </button>
              <button
                type="button"
                onClick={() => cyRef.current?.zoom((cyRef.current?.zoom() ?? 1) * 1.25)}
                className="rounded border border-[#D5DBE4] bg-white p-1 hover:bg-[#F8F9FB]"
                aria-label="Zoom in"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => cyRef.current?.zoom((cyRef.current?.zoom() ?? 1) * 0.8)}
                className="rounded border border-[#D5DBE4] bg-white p-1 hover:bg-[#F8F9FB]"
                aria-label="Zoom out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => cyRef.current?.fit(undefined, 28)}
                className="rounded border border-[#D5DBE4] bg-white p-1 hover:bg-[#F8F9FB]"
                aria-label="Fit graph to screen"
              >
                <Maximize2 className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setFindNode("");
                  void loadGraph();
                }}
                className="rounded border border-[#D5DBE4] bg-white p-1 hover:bg-[#F8F9FB]"
                aria-label="Reset graph"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="relative h-[520px] w-full bg-white">
            <div ref={cyContainerRef} className="h-full w-full" aria-label="Bipartite network graph" />
            {loading && (
              <div className="absolute inset-0 flex items-center justify-center bg-white/85">
                <LoadingBlock label="Extracting bounded bipartite subgraph…" />
              </div>
            )}
            {!loading && !error && graph && graph.nodes.length === 0 && (
              <div className="absolute inset-0 flex items-center justify-center bg-white px-6 text-center text-xs text-[#8792A2]">
                No connected nodes found for seed {activeSeeds.join(", ")}. Try another account ID.
              </div>
            )}
            {hovered && (
              <div className="mono pointer-events-none absolute bottom-3 left-3 rounded border border-[#E8EBF0] bg-white/95 px-2.5 py-1 text-[11px] text-[#171923] shadow-xs">
                {hovered}
              </div>
            )}
            {graph && (
              <div className="mono pointer-events-none absolute bottom-3 right-3 rounded border border-[#E8EBF0] bg-white/95 px-2.5 py-1 text-[10px] text-[#697386]">
                {graph.nodes.length} nodes · {graph.edges.length} edges
                {graph.truncated ? " · capped" : ""}
                {droppedEdges > 0 ? ` · ${droppedEdges} invalid skipped` : ""}
              </div>
            )}
          </div>
        </Card>

        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#171923]">Selection Inspector</h3>
          <p className="mt-0.5 text-xs text-[#8792A2]">
            Click any node or edge in the bipartite graph.
          </p>

          <div className="mt-4 space-y-3 text-xs">
            {selectedNode ? (
              <>
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-[#8792A2]">
                    {selectedNode.node_type}
                  </p>
                  <p className="mono mt-0.5 text-sm font-semibold text-[#171923]">
                    {selectedNode.id}
                  </p>
                </div>
                <div className="space-y-1.5 rounded border border-[#E8EBF0] bg-[#F8F9FB] p-2.5">
                  <div className="flex justify-between">
                    <span className="text-[#697386]">Degree in view</span>
                    <span className="mono font-medium">{selectedNode.degree_in_view}</span>
                  </div>
                  {selectedNode.node_type === "account" && (
                    <>
                      <div className="flex items-center justify-between">
                        <span className="text-[#697386]">Model Score</span>
                        <ScoreBadge score={selectedNode.model_score} />
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#697386]">Source</span>
                        <SourceBadge source={selectedNode.prediction_source} />
                      </div>
                    </>
                  )}
                </div>
                {selectedNode.node_type === "account" && (
                  <div className="space-y-2">
                    <button
                      type="button"
                      onClick={() => onInspectAccount(selectedNode.id)}
                      className="w-full rounded bg-[#315EFB] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#2448D8]"
                    >
                      Open Account Investigation
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSeedInput(selectedNode.id);
                        setActiveSeeds([selectedNode.id]);
                      }}
                      className="w-full rounded border border-[#D5DBE4] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB]"
                    >
                      Expand Around Account
                    </button>
                  </div>
                )}
              </>
            ) : selectedEdge ? (
              <div className="space-y-2 rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3">
                <p className="font-semibold text-[#171923]">Bipartite Edge</p>
                <p className="mono text-[11px] text-[#697386]">
                  {selectedEdge.account_id} ↔ {selectedEdge.counterparty_id}
                </p>
                <div className="space-y-1 pt-1">
                  <div className="flex justify-between">
                    <span>Direction</span>
                    <span className="font-medium">{selectedEdge.direction}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Transactions</span>
                    <span className="mono">{fmtInt(selectedEdge.txn_count)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Credits</span>
                    <span className="mono">{fmtInr(selectedEdge.gross_credit_inr)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Debits</span>
                    <span className="mono">{fmtInr(selectedEdge.gross_debit_inr)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Reversals</span>
                    <span className="mono">{fmtInt(selectedEdge.reversal_count)}</span>
                  </div>
                </div>
              </div>
            ) : (
              <p className="rounded border border-dashed border-[#D5DBE4] p-4 text-center text-[#8792A2]">
                No node or edge selected.
              </p>
            )}
          </div>

          <p className="mt-5 border-t border-[#E8EBF0] pt-3 text-[11px] leading-relaxed text-[#8792A2]">
            Bounded strictly to ≤250 nodes and ≤400 edges. Never loads the full 7.4M-row graph.{" "}
            <span className="mono">CP_*</span> nodes are external/pseudo counterparties.
          </p>
        </Card>
      </div>
    </div>
  );
}
