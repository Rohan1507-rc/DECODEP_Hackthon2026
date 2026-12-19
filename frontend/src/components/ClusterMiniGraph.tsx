import { useEffect, useRef, useState } from "react";
import cytoscape, { type Core } from "cytoscape";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { NetworkMemberRow } from "../api/intelligenceTypes";
import { validateCytoscapeElements } from "../utils/chartData";

/**
 * Embedded read-only Cytoscape.js graph rendering the shared-counterparty
 * account-pair backbone inside a candidate cluster dossier.
 *
 * NOTE: Does NOT emit orphaned `CP_*` nodes with no incident edges — shared
 * counterparty identifiers are displayed transparently in the accompanying
 * provenance chip list. Every edge represents measured `shared_cp_cnt >= 2`.
 */
export function ClusterMiniGraph({
  members,
  edges,
  onSelectAccount,
}: {
  members: NetworkMemberRow[];
  edges: {
    account_a: string;
    account_b: string;
    shared_cp_cnt: number;
    same_branch?: boolean;
  }[];
  sharedCounterparties?: string[];
  onSelectAccount?: (accountId: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);

  const cappedMembers = members.slice(0, 30);
  const memberIds = new Set(cappedMembers.map((m) => m.account_id));
  const validEdges = edges
    .filter((e) => memberIds.has(e.account_a) && memberIds.has(e.account_b))
    .slice(0, 120);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || cappedMembers.length === 0) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const rawNodes = cappedMembers.map((m) => ({
      data: {
        id: m.account_id,
        label: m.account_id.replace("ACCT_", "A_"),
        score: m.model_score ?? -1,
        source: m.prediction_source ?? "unknown",
        role:
          m.prediction_source === "cv_oof"
            ? "oof"
            : m.prediction_source === "frozen_baseline_v1"
              ? "frozen"
              : "other",
      },
    }));

    const rawEdges = validEdges.map((e, i) => ({
      data: {
        id: `ce_${e.account_a}_${e.account_b}_${i}`,
        source: e.account_a,
        target: e.account_b,
        label: `${e.shared_cp_cnt} CP`,
        weight: Math.max(1, Number(e.shared_cp_cnt) || 1),
        sameBranch: e.same_branch ? "yes" : "no",
      },
    }));

    const { nodes, edges: safeEdges } = validateCytoscapeElements(rawNodes, rawEdges);

    const cy = cytoscape({
      container: el,
      elements: [...nodes, ...safeEdges],
      style: [
        {
          selector: "node",
          style: {
            shape: "ellipse",
            "background-color": "#315EFB",
            color: "#171923",
            label: "data(label)",
            "font-size": 10,
            "font-family": "ui-monospace, monospace",
            "text-valign": "bottom",
            "text-margin-y": 5,
            width: 28,
            height: 28,
            "border-width": 2,
            "border-color": "#FFFFFF",
          },
        },
        {
          selector: "node[role = 'oof']",
          style: { "background-color": "#3730A3" },
        },
        {
          selector: "node[role = 'frozen']",
          style: { "background-color": "#315EFB" },
        },
        {
          selector: "edge",
          style: {
            width: "mapData(weight, 2, 7, 1.5, 4.5)",
            "line-color": "#7C9CF8",
            "curve-style": "straight",
            label: "data(label)",
            "font-size": 8,
            color: "#334155",
            "text-background-color": "#FFFFFF",
            "text-background-opacity": 0.92,
            "text-background-padding": "2px",
          },
        },
        {
          selector: "edge[sameBranch = 'yes']",
          style: { "line-color": "#BE123C" },
        },
        {
          selector: ":selected",
          style: { "border-color": "#171923", "border-width": 3 },
        },
      ],
      layout: {
        name: safeEdges.length > 0 && cappedMembers.length <= 12 ? "circle" : "cose",
        padding: 36,
        animate: false,
      },
      wheelSensitivity: 0.25,
      minZoom: 0.4,
      maxZoom: 3,
    });

    cy.on("mouseover", "node", (evt) => {
      const d = evt.target.data();
      const s = d.score >= 0 ? Number(d.score).toFixed(3) : "n/a";
      setHovered(`${d.id} · ${d.source} · score ${s}`);
    });
    cy.on("mouseout", "node", () => setHovered(null));
    cy.on("mouseover", "edge", (evt) => {
      const d = evt.target.data();
      setHovered(
        `${d.source} ↔ ${d.target} · ${d.label}${d.sameBranch === "yes" ? " · same branch" : ""}`,
      );
    });
    cy.on("mouseout", "edge", () => setHovered(null));
    if (onSelectAccount) {
      cy.on("tap", "node", (evt) => onSelectAccount(String(evt.target.id())));
    }

    cy.fit(undefined, 28);
    cyRef.current = cy;

    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            cy.resize();
            cy.fit(undefined, 28);
          })
        : null;
    ro?.observe(el);

    return () => {
      ro?.disconnect();
      cy.destroy();
      cyRef.current = null;
    };
  }, [members, edges, onSelectAccount, cappedMembers.length, validEdges.length]);

  if (cappedMembers.length === 0) {
    return (
      <div className="flex h-48 items-center justify-center rounded border border-dashed border-[#D5DBE4] bg-[#F8F9FB] text-xs text-[#8792A2]">
        No connected accounts available to visualize for this cluster.
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-md border border-[#E8EBF0] bg-[#F8F9FB]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E8EBF0] bg-white px-3 py-1.5 text-[11px] text-[#697386]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[#3730A3]" /> cv_oof account
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[#315EFB]" /> frozen test account
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-[#BE123C]" /> same-branch shared CP
          </span>
          <span className="hidden text-[#8792A2] md:inline">
            Click node to investigate · Edge label = shared CP count
          </span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => cyRef.current?.zoom((cyRef.current?.zoom() ?? 1) * 1.25)}
            className="rounded border border-[#E8EBF0] p-1 hover:bg-[#F8F9FB]"
            aria-label="Zoom in cluster graph"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => cyRef.current?.zoom((cyRef.current?.zoom() ?? 1) * 0.8)}
            className="rounded border border-[#E8EBF0] p-1 hover:bg-[#F8F9FB]"
            aria-label="Zoom out cluster graph"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => cyRef.current?.fit(undefined, 28)}
            className="inline-flex items-center gap-1 rounded border border-[#E8EBF0] px-2 py-0.5 text-[10px] font-medium hover:bg-[#F8F9FB]"
          >
            <Maximize2 className="h-3 w-3" /> Fit
          </button>
        </div>
      </div>
      <div className="relative">
        <div ref={containerRef} className="h-72 w-full" aria-label="Candidate cluster graph" />
        {hovered && (
          <div className="mono pointer-events-none absolute bottom-2 left-2 rounded border border-[#E8EBF0] bg-white/95 px-2 py-1 text-[10px] text-[#171923] shadow-xs">
            {hovered}
          </div>
        )}
      </div>
      <div className="border-t border-[#E8EBF0] bg-white px-3 py-1 text-[10px] text-[#8792A2]">
        Showing {cappedMembers.length} account(s) and {validEdges.length} shared-counterparty
        backbone edge(s). Shared CP_* IDs are listed below (never plotted as disconnected nodes).
      </div>
    </div>
  );
}
