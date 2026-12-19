import { useEffect, useState } from "react";
import { api } from "./api/client";
import type { PageId } from "./api/types";
import { Layout } from "./components/Layout";
import { AccountInvestigationPage } from "./pages/AccountInvestigationPage";
import { CoordinatedNetworksPage } from "./pages/CoordinatedNetworksPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { DetectionPage } from "./pages/DetectionPage";
import { FlowEvidenceLabPage } from "./pages/FlowEvidenceLabPage";
import { IntelligenceOverviewPage } from "./pages/IntelligenceOverviewPage";
import { NetworkExplorerPage } from "./pages/NetworkExplorerPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SuspiciousAccountsPage } from "./pages/SuspiciousAccountsPage";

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
    </Layout>
  );
}
