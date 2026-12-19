import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ActivityHeatmap } from "./components/ActivityHeatmap";
import { FlowSankey } from "./components/FlowSankey";
import { GlossaryTip } from "./components/GlossaryTip";
import { WalkthroughPage } from "./pages/WalkthroughPage";
import { applyLogDisplay, sanitizeSeries, validateCytoscapeElements } from "./utils/chartData";

describe("Judge-ready walkthrough, glossary & graph repair utilities", () => {
  it("steps through the 8-step platform guide and fires demo navigation", () => {
    const onNavigate = vi.fn();
    const onInspect = vi.fn();
    render(
      <WalkthroughPage onNavigate={onNavigate} onInspectDemoAccount={onInspect} />,
    );

    expect(screen.getByText(/Step 1 of 8 — The Problem/)).toBeInTheDocument();
    fireEvent.click(screen.getByText("Next"));
    expect(screen.getByText(/Step 2 of 8 — The Dataset/)).toBeInTheDocument();

    fireEvent.click(screen.getByText("Demo Account: ACCT_044172"));
    expect(onInspect).toHaveBeenCalledWith("ACCT_044172");

    fireEvent.click(screen.getByText("Demo Cluster: COMP_00001"));
    expect(onNavigate).toHaveBeenCalledWith("coordinated-networks");
  });

  it("opens and closes plain-English GlossaryTip tooltip accessibly", () => {
    render(<GlossaryTip id="loao" />);
    const btn = screen.getByRole("button", { name: /Explain LOAO/i });
    fireEvent.click(btn);
    expect(screen.getByRole("tooltip")).toHaveTextContent(/removing the account itself/i);
    fireEvent.blur(btn);
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
  });

  it("sanitizes non-finite chart values and applies safe log scaling", () => {
    const cleaned = sanitizeSeries(
      [
        { bucket: "0.0–0.1", count: Number.NaN },
        { bucket: "0.1–0.2", count: 99 },
      ],
      ["count"],
    );
    expect(cleaned[0].count).toBe(0);
    expect(cleaned[1].count).toBe(99);

    const logged = applyLogDisplay(cleaned, "count", true);
    expect(logged[0]._plot).toBe(0);
    expect(logged[1]._raw).toBe(99);
    expect(logged[1]._plot).toBeCloseTo(2.0, 5);
  });

  it("validates Cytoscape elements by deduplicating nodes and dropping dangling edges", () => {
    const res = validateCytoscapeElements(
      [
        { data: { id: "ACCT_1" } },
        { data: { id: "ACCT_1" } }, // duplicate
        { data: { id: "CP_1" } },
      ],
      [
        { data: { id: "e1", source: "ACCT_1", target: "CP_1" } },
        { data: { id: "e2", source: "ACCT_1", target: "MISSING_NODE" } },
      ],
    );
    expect(res.nodes).toHaveLength(2);
    expect(res.edges).toHaveLength(1);
    expect(res.droppedEdges).toBe(1);
  });

  it("renders FlowSankey and ActivityHeatmap cleanly with real-shaped data", () => {
    render(
      <div>
        <FlowSankey
          accountId="ACCT_044172"
          inflows={[{ counterparty_id: "CP_IN1", tx_cnt: 3, total_amt: 50000 }]}
          outflows={[{ counterparty_id: "CP_OUT1", tx_cnt: 2, total_amt: 45000 }]}
        />
        <ActivityHeatmap
          cells={[{ dow: 1, hour: 14, tx_cnt: 5, total_amt: 20000 }]}
          maxCellTx={5}
          totalTransactions={5}
        />
      </div>,
    );
    expect(screen.getByText("CP_IN1")).toBeInTheDocument();
    expect(screen.getByText("CP_OUT1")).toBeInTheDocument();
    expect(screen.getByLabelText(/Mon 14:00 — 5 tx/)).toBeInTheDocument();
  });
});
