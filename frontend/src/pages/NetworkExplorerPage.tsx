import { useCallback, useEffect, useRef, useState } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Search } from "lucide-react";
import { api } from "../api/client";
import type { NetworkEdge, NetworkNode, NetworkSubgraphResponse } from "../api/types";
import { Card, ErrorBlock, LoadingBlock, ScoreBadge, SourceBadge } from "../components/ui";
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

  const [graph, setGraph] = useState<NetworkSubgraphResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedNode, setSelectedNode] = useState<NetworkNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<NetworkEdge | null>(null);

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

  useEffect(() => {
    if (!cyContainerRef.current || !graph) return;
    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const elements = [
      ...graph.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.label,
          node_type: n.node_type,
          is_seed: n.is_seed ? "yes" : "no",
          score: n.model_score ?? -1,
        },
      })),
      ...graph.edges.map((e) => ({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          label: `${e.txn_count} tx`,
          direction: e.direction,
        },
      })),
    ];

    const cy = cytoscape({
      container: cyContainerRef.current,
      elements,
      style: [
        {
          selector: "node[node_type = 'account']",
          style: {
            shape: "ellipse",
            "background-color": "#1D4E89",
            color: "#181A1F",
            label: "data(label)",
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
            "background-color": "#9B2C2C",
            width: 30,
            height: 30,
            "border-width": 3,
            "border-color": "#FDF2F2",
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
            label: "data(label)",
            "font-size": 8,
            "font-family": "ui-monospace, monospace",
            "text-valign": "bottom",
            "text-margin-y": 3,
            width: 18,
            height: 18,
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.5,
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
            "line-color": "#1D4E89",
          },
        },
        {
          selector: ":selected",
          style: {
            "border-color": "#181A1F",
            "border-width": 3,
            "line-color": "#181A1F",
          },
        },
      ],
      layout: {
        name: "cose",
        animate: false,
        idealEdgeLength: () => 85,
        nodeRepulsion: () => 6000,
      },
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
    cyRef.current = cy;

    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [graph]);

  return (
    <div className="space-y-4">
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
            className="flex-1 min-w-[240px]"
          >
            <label htmlFor="seed-input" className="block text-[11px] font-medium uppercase tracking-wide text-[#555B66]">
              Seed Account(s) (1–5, comma-separated)
            </label>
            <div className="mt-1 flex gap-2">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#767D89]" />
                <input
                  id="seed-input"
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="mono w-full rounded border border-[#D6D3CC] bg-white py-1.5 pl-8 pr-3 text-xs focus:border-[#1D4E89] focus:outline-none"
                />
              </div>
              <button
                type="submit"
                className="rounded bg-[#1D4E89] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#163C6B]"
              >
                Explore
              </button>
            </div>
          </form>

          <div>
            <label className="block text-[11px] font-medium uppercase tracking-wide text-[#555B66]">
              Hops
            </label>
            <div className="mt-1 inline-flex rounded border border-[#D6D3CC] bg-[#F7F6F3] p-0.5">
              {([1, 2] as const).map((h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setHops(h)}
                  className={`rounded px-2.5 py-1 text-xs font-medium ${
                    hops === h ? "bg-white text-[#1D4E89]" : "text-[#555B66]"
                  }`}
                >
                  {h}-hop
                </button>
              ))}
            </div>
          </div>

          <div>
            <label htmlFor="max-nodes" className="block text-[11px] font-medium uppercase tracking-wide text-[#555B66]">
              Max Nodes (≤250)
            </label>
            <input
              id="max-nodes"
              type="number"
              min={10}
              max={250}
              value={maxNodes}
              onChange={(e) => setMaxNodes(Math.min(250, Math.max(10, Number(e.target.value) || 100)))}
              className="mono mt-1 w-24 rounded border border-[#D6D3CC] bg-white px-2.5 py-1.5 text-xs"
            />
          </div>

          <div>
            <label htmlFor="max-edges" className="block text-[11px] font-medium uppercase tracking-wide text-[#555B66]">
              Max Edges (≤400)
            </label>
            <input
              id="max-edges"
              type="number"
              min={10}
              max={400}
              value={maxEdges}
              onChange={(e) => setMaxEdges(Math.min(400, Math.max(10, Number(e.target.value) || 200)))}
              className="mono mt-1 w-24 rounded border border-[#D6D3CC] bg-white px-2.5 py-1.5 text-xs"
            />
          </div>
        </div>
      </Card>

      {error && <ErrorBlock message={error} onRetry={loadGraph} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <Card className="relative overflow-hidden lg:col-span-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E3DE] bg-[#FAF9F7] px-4 py-2 text-xs text-[#555B66]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#9B2C2C]" /> Seed Account
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full bg-[#1D4E89]" /> Connected Account
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-xs border border-[#64748B] bg-[#E5E7EB]" /> Counterparty (CP_*)
              </span>
            </div>
            {graph && (
              <span className="mono text-[11px]">
                {graph.nodes.length} nodes · {graph.edges.length} edges
                {graph.truncated ? " (capped)" : ""}
              </span>
            )}
          </div>
          {loading ? (
            <LoadingBlock label="Extracting bounded bipartite subgraph…" />
          ) : (
            <div ref={cyContainerRef} className="h-[520px] w-full bg-white" />
          )}
        </Card>

        <Card className="p-4">
          <h3 className="text-sm font-semibold text-[#181A1F]">Selection Inspector</h3>
          <p className="mt-0.5 text-xs text-[#767D89]">
            Click any node or edge in the bipartite graph.
          </p>

          <div className="mt-4 space-y-3 text-xs">
            {selectedNode ? (
              <>
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-wide text-[#767D89]">
                    {selectedNode.node_type}
                  </p>
                  <p className="mono mt-0.5 text-sm font-semibold text-[#181A1F]">
                    {selectedNode.id}
                  </p>
                </div>
                <div className="rounded border border-[#ECEAE4] bg-[#FAF9F7] p-2.5 space-y-1.5">
                  <div className="flex justify-between">
                    <span className="text-[#555B66]">Degree in view</span>
                    <span className="mono font-medium">{selectedNode.degree_in_view}</span>
                  </div>
                  {selectedNode.node_type === "account" && (
                    <>
                      <div className="flex items-center justify-between">
                        <span className="text-[#555B66]">Model Score</span>
                        <ScoreBadge score={selectedNode.model_score} />
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-[#555B66]">Source</span>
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
                      className="w-full rounded bg-[#1D4E89] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#163C6B]"
                    >
                      Open Account Investigation
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSeedInput(selectedNode.id);
                        setActiveSeeds([selectedNode.id]);
                      }}
                      className="w-full rounded border border-[#D6D3CC] bg-white px-3 py-1.5 text-xs font-medium text-[#181A1F] hover:bg-[#F7F6F3]"
                    >
                      Expand Around Account
                    </button>
                  </div>
                )}
              </>
            ) : selectedEdge ? (
              <div className="space-y-2 rounded border border-[#ECEAE4] bg-[#FAF9F7] p-3">
                <p className="font-semibold text-[#181A1F]">Bipartite Edge</p>
                <p className="mono text-[11px] text-[#555B66]">
                  {selectedEdge.account_id} ↔ {selectedEdge.counterparty_id}
                </p>
                <div className="space-y-1 pt-1">
                  <div className="flex justify-between"><span>Direction</span><span className="font-medium">{selectedEdge.direction}</span></div>
                  <div className="flex justify-between"><span>Transactions</span><span className="mono">{fmtInt(selectedEdge.txn_count)}</span></div>
                  <div className="flex justify-between"><span>Credits</span><span className="mono">{fmtInr(selectedEdge.gross_credit_inr)}</span></div>
                  <div className="flex justify-between"><span>Debits</span><span className="mono">{fmtInr(selectedEdge.gross_debit_inr)}</span></div>
                  <div className="flex justify-between"><span>Reversals</span><span className="mono">{fmtInt(selectedEdge.reversal_count)}</span></div>
                </div>
              </div>
            ) : (
              <p className="rounded border border-dashed border-[#D6D3CC] p-4 text-center text-[#767D89]">
                No node or edge selected.
              </p>
            )}
          </div>

          <p className="mt-5 border-t border-[#ECEAE4] pt-3 text-[11px] leading-relaxed text-[#767D89]">
            Bounded strictly to ≤250 nodes and ≤400 edges. Never loads the full 7.4M-row graph.
            <span className="mono"> CP_*</span> nodes are external/pseudo counterparties.
          </p>
        </Card>
      </div>
    </div>
  );
}
