import type { ReactNode } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Compass,
  Database,
  FileText,
  GitBranch,
  Layers,
  LayoutDashboard,
  Network,
  ShieldAlert,
  Sparkles,
  UserSearch,
} from "lucide-react";
import type { PageId } from "../api/types";
import { BrandMark } from "./BrandMark";

interface NavItem {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_GROUPS: { label: string; items: NavItem[] }[] = [
  {
    label: "Start",
    items: [
      { id: "walkthrough", label: "Start Here (Tour)", icon: Compass },
      { id: "overview", label: "Overview", icon: LayoutDashboard },
    ],
  },
  {
    label: "Investigate",
    items: [
      { id: "accounts", label: "Suspicious Accounts", icon: ShieldAlert },
      { id: "investigation", label: "Account Investigation", icon: UserSearch },
      { id: "flow-evidence", label: "Flow & Evidence Lab", icon: Layers },
      { id: "network", label: "Network Explorer", icon: Network },
    ],
  },
  {
    label: "Intelligence",
    items: [
      { id: "intelligence", label: "Intelligence Overview", icon: Sparkles },
      { id: "coordinated-networks", label: "Coordinated Networks", icon: GitBranch },
      { id: "detection", label: "Detection Centre", icon: Activity },
    ],
  },
  {
    label: "Governance",
    items: [
      { id: "reports", label: "Investigation Reports", icon: FileText },
      { id: "datasets", label: "Dataset Management", icon: Database },
    ],
  },
];

const PAGE_META: Record<PageId, { title: string; subtitle: string }> = {
  walkthrough: {
    title: "Platform Guide",
    subtitle: "Interactive 8-step walkthrough for judges, banking reviewers & engineers",
  },
  overview: {
    title: "Overview",
    subtitle: "Real NFPC Phase 1 dataset coverage, separate model score distributions & runs",
  },
  intelligence: {
    title: "Intelligence Overview",
    subtitle: "Five complementary detection layers: behaviour, flow, peers, networks & evidence",
  },
  detection: {
    title: "Detection Centre",
    subtitle: "Inference-only runs over frozen class-weighted baseline models",
  },
  accounts: {
    title: "Suspicious Accounts",
    subtitle: "Ranked investigation queue with strict cv_oof vs frozen_baseline_v1 separation",
  },
  investigation: {
    title: "Account Investigation",
    subtitle: "Profile, measured evidence vs interpretations, monthly activity & case notes",
  },
  "flow-evidence": {
    title: "Flow & Evidence Lab",
    subtitle: "Pass-through proximity, explain_v2 provenance, occlusion & unified timeline",
  },
  network: {
    title: "Network Explorer",
    subtitle: "Bounded bipartite ACCT_* ↔ CP_* subgraph exploration (≤250 nodes)",
  },
  "coordinated-networks": {
    title: "Coordinated Networks",
    subtitle: "Shared-counterparty candidate clusters, side-by-side comparison & 4-hop paths",
  },
  reports: {
    title: "Investigation Reports",
    subtitle: "Audit-ready Markdown, JSON & formula-safe CSV dossiers",
  },
  datasets: {
    title: "Dataset Management",
    subtitle: "Source metadata, schema validation checks & anti-leakage boundaries",
  },
};

export function Layout({
  activePage,
  onNavigate,
  collapsed,
  onToggleCollapse,
  activeModelId,
  apiStatus,
  children,
}: {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  activeModelId: string | null;
  apiStatus: "ok" | "degraded" | "offline" | "loading";
  children: ReactNode;
}) {
  const statusStyles = {
    ok: "bg-[#ECFDF5] text-[#0D7A5F] border-[#A7F3D0]",
    degraded: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
    offline: "bg-[#FFF1F2] text-[#BE123C] border-[#FECDD3]",
    loading: "bg-[#F3F5F8] text-[#697386] border-[#E8EBF0]",
  };
  const dotColors = {
    ok: "bg-[#0D7A5F]",
    degraded: "bg-[#B45309]",
    offline: "bg-[#BE123C]",
    loading: "bg-[#8792A2]",
  };
  const statusText = {
    ok: "API Live",
    degraded: "Degraded",
    offline: "Offline",
    loading: "Connecting…",
  };
  const meta = PAGE_META[activePage];

  return (
    <div className="flex min-h-screen bg-[#F8F9FB] text-[#171923]">
      <aside
        className={`sticky top-0 flex h-screen shrink-0 flex-col border-r border-[#E8EBF0] bg-white transition-[width] duration-150 ${
          collapsed ? "w-[68px]" : "w-[248px]"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-[#E8EBF0] px-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <BrandMark className="h-8 w-8 shrink-0" />
            {!collapsed && (
              <div className="min-w-0">
                <p className="truncate text-[13px] font-bold tracking-[-0.02em] text-[#171923]">
                  MULEGUARD <span className="text-[#315EFB]">AI</span>
                </p>
                <p className="truncate text-[10px] font-medium uppercase tracking-[0.06em] text-[#697386]">
                  Financial Intelligence
                </p>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[#E8EBF0] text-[#697386] transition-colors hover:bg-[#F3F5F8] hover:text-[#171923]"
          >
            {collapsed ? (
              <ChevronRight className="h-3.5 w-3.5" />
            ) : (
              <ChevronLeft className="h-3.5 w-3.5" />
            )}
          </button>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-2.5 py-3" aria-label="Primary navigation">
          {NAV_GROUPS.map((group) => (
            <div key={group.label} className="space-y-0.5">
              {!collapsed && (
                <p className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-[#8792A2]">
                  {group.label}
                </p>
              )}
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onNavigate(item.id)}
                    aria-current={active ? "page" : undefined}
                    title={collapsed ? item.label : undefined}
                    className={`group relative flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] transition-all duration-100 ${
                      active
                        ? "bg-[#EEF2FF] font-semibold text-[#315EFB]"
                        : "font-medium text-[#697386] hover:bg-[#F3F5F8] hover:text-[#171923]"
                    } ${collapsed ? "justify-center" : ""}`}
                  >
                    {active && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-[#315EFB]" />
                    )}
                    <Icon
                      className={`h-[16px] w-[16px] shrink-0 transition-colors ${
                        active ? "text-[#315EFB]" : "text-[#8792A2] group-hover:text-[#171923]"
                      }`}
                    />
                    {!collapsed && <span className="truncate">{item.label}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        {!collapsed && (
          <div className="border-t border-[#E8EBF0] bg-[#F8F9FB]/70 px-3.5 py-3 text-[11px] leading-relaxed text-[#697386]">
            <p className="font-semibold text-[#171923]">Workstation Mode</p>
            <p className="mt-0.5 text-[#8792A2]">
              Local only · no auth/TLS. Scores are uncalibrated triage rankings.
            </p>
          </div>
        )}
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-[#E8EBF0] bg-white/95 px-6 backdrop-blur-xs">
          <div className="min-w-0">
            <h1 className="truncate text-[17px] font-semibold tracking-[-0.02em] text-[#171923]">
              {meta.title}
            </h1>
            <p className="hidden truncate text-[12px] text-[#697386] sm:block">
              {meta.subtitle}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2 text-xs">
            <span className="hidden items-center gap-1 rounded-full border border-[#C7D2FE] bg-[#EEF2FF] px-2.5 py-1 text-[10.5px] font-semibold tracking-wide text-[#315EFB] lg:inline-flex">
              NFPC RESEARCH
            </span>
            <span className="hidden items-center gap-1.5 rounded-full border border-[#E8EBF0] bg-[#F8F9FB] px-2.5 py-1 text-[11px] font-medium text-[#697386] sm:inline-flex">
              <span className="h-1.5 w-1.5 rounded-full bg-[#315EFB]" />
              nfpc-phase1 · INR
            </span>
            {activeModelId && (
              <span className="mono hidden rounded-full border border-[#E8EBF0] bg-[#F8F9FB] px-2.5 py-1 text-[11px] text-[#697386] md:inline-flex">
                {activeModelId}
              </span>
            )}
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${statusStyles[apiStatus]}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${dotColors[apiStatus]}`} />
              {statusText[apiStatus]}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 px-6 py-6">{children}</main>
      </div>
    </div>
  );
}
