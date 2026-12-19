import { Suspense, lazy, useEffect, useState } from "react";
import { api } from "./api/client";
import type { PageId } from "./api/types";
import { Layout } from "./components/Layout";
import { LoadingBlock } from "./components/ui";

const WalkthroughPage = lazy(() =>
  import("./pages/WalkthroughPage").then((m) => ({ default: m.WalkthroughPage })),
);
const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage })),
);
const IntelligenceOverviewPage = lazy(() =>
  import("./pages/IntelligenceOverviewPage").then((m) => ({
    default: m.IntelligenceOverviewPage,
  })),
);
const DetectionPage = lazy(() =>
  import("./pages/DetectionPage").then((m) => ({ default: m.DetectionPage })),
);
const SuspiciousAccountsPage = lazy(() =>
  import("./pages/SuspiciousAccountsPage").then((m) => ({
    default: m.SuspiciousAccountsPage,
  })),
);
const AccountInvestigationPage = lazy(() =>
  import("./pages/AccountInvestigationPage").then((m) => ({
    default: m.AccountInvestigationPage,
  })),
);
const FlowEvidenceLabPage = lazy(() =>
  import("./pages/FlowEvidenceLabPage").then((m) => ({
    default: m.FlowEvidenceLabPage,
  })),
);
const NetworkExplorerPage = lazy(() =>
  import("./pages/NetworkExplorerPage").then((m) => ({
    default: m.NetworkExplorerPage,
  })),
);
const CoordinatedNetworksPage = lazy(() =>
  import("./pages/CoordinatedNetworksPage").then((m) => ({
    default: m.CoordinatedNetworksPage,
  })),
);
const ReportsPage = lazy(() =>
  import("./pages/ReportsPage").then((m) => ({ default: m.ReportsPage })),
);
const DatasetsPage = lazy(() =>
  import("./pages/DatasetsPage").then((m) => ({ default: m.DatasetsPage })),
);

export function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [selectedAccountId, setSelectedAccountId] = useState("ACCT_000845");
  const [activeModelId, setActiveModelId] = useState<string | null>(null);
  const [apiStatus, setApiStatus] = useState<"ok" | "degraded" | "offline" | "loading">("loading");

  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try {
        const h = await api.health();
        if (!mounted) return;
        setApiStatus(h.status);
        const r = await api.runs();
        if (!mounted) return;
        const latest = r.runs.find((x) => x.status === "completed");
        if (latest) setActiveModelId(latest.model_id);
      } catch {
        if (mounted) setApiStatus("offline");
      }
    };
    void check();
    return () => {
      mounted = false;
    };
  }, []);

  const openInvestigation = (accountId: string) => {
    setSelectedAccountId(accountId);
    setActivePage("investigation");
  };

  const openFlowLab = (accountId: string) => {
    setSelectedAccountId(accountId);
    setActivePage("flow-evidence");
  };

  const openNetwork = (accountId: string) => {
    setSelectedAccountId(accountId);
    setActivePage("network");
  };

  const openReport = (accountId: string) => {
    setSelectedAccountId(accountId);
    setActivePage("reports");
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      collapsed={sidebarCollapsed}
      onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
      activeModelId={activeModelId}
      apiStatus={apiStatus}
    >
      <Suspense fallback={<LoadingBlock label="Loading workspace module…" />}>
        {activePage === "walkthrough" && (
          <WalkthroughPage
            onNavigate={setActivePage}
            onInspectDemoAccount={openFlowLab}
          />
        )}
        {activePage === "overview" && <OverviewPage onNavigate={setActivePage} />}
        {activePage === "intelligence" && (
          <IntelligenceOverviewPage onNavigate={setActivePage} />
        )}
        {activePage === "detection" && (
          <DetectionPage onRunCompleted={(modelId) => setActiveModelId(modelId)} />
        )}
        {activePage === "accounts" && (
          <SuspiciousAccountsPage onSelectAccount={openInvestigation} />
        )}
        {activePage === "investigation" && (
          <AccountInvestigationPage
            accountId={selectedAccountId}
            onChangeAccount={setSelectedAccountId}
            onOpenNetwork={openNetwork}
            onOpenReport={openReport}
          />
        )}
        {activePage === "flow-evidence" && (
          <FlowEvidenceLabPage
            accountId={selectedAccountId}
            onChangeAccount={setSelectedAccountId}
          />
        )}
        {activePage === "network" && (
          <NetworkExplorerPage
            initialSeed={selectedAccountId}
            onInspectAccount={openInvestigation}
          />
        )}
        {activePage === "coordinated-networks" && (
          <CoordinatedNetworksPage onInspectAccount={openInvestigation} />
        )}
        {activePage === "reports" && (
          <ReportsPage
            accountId={selectedAccountId}
            onChangeAccount={setSelectedAccountId}
          />
        )}
        {activePage === "datasets" && <DatasetsPage />}
      </Suspense>
    </Layout>
  );
}
