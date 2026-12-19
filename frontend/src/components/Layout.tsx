import type { ReactNode } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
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

interface NavItem {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "intelligence", label: "Intelligence Overview", icon: Sparkles },
  { id: "detection", label: "Detection Centre", icon: Activity },
  { id: "accounts", label: "Suspicious Accounts", icon: ShieldAlert },
  { id: "investigation", label: "Account Investigation", icon: UserSearch },
  { id: "flow-evidence", label: "Flow & Evidence Lab", icon: Layers },
  { id: "network", label: "Network Explorer", icon: Network },
  { id: "coordinated-networks", label: "Coordinated Networks", icon: GitBranch },
  { id: "reports", label: "Investigation Reports", icon: FileText },
  { id: "datasets", label: "Dataset Management", icon: Database },
];

const PAGE_TITLES: Record<PageId, string> = {
  overview: "Overview Dashboard",
  intelligence: "Intelligence Overview",
  detection: "Detection Centre",
  accounts: "Suspicious Accounts",
  investigation: "Account Investigation",
  "flow-evidence": "Flow, Evidence & Timeline Lab",
  network: "Network Explorer",
  "coordinated-networks": "Coordinated Networks",
  reports: "Investigation Reports",
  datasets: "Dataset Management",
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
    ok: "bg-[#F0FDF4] text-[#166534] border-[#C6E6D0]",
    degraded: "bg-[#FFFBEB] text-[#92400E] border-[#F1D8A6]",
    offline: "bg-[#FDF2F2] text-[#9B2C2C] border-[#E9C4C4]",
    loading: "bg-[#F4F6F9] text-[#555B66] border-[#DCE1E8]",
  };
  const statusText = {
    ok: "API Connected",
    degraded: "API Degraded",
    offline: "API Offline",
    loading: "Checking API…",
  };

  return (
    <div className="flex min-h-screen bg-[#F7F6F3] text-[#181A1F]">
      <aside
        className={`flex shrink-0 flex-col border-r border-[#E5E3DE] bg-white transition-[width] duration-150 ${
          collapsed ? "w-16" : "w-60"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-[#E5E3DE] px-3.5">
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold tracking-tight text-[#181A1F]">
                MULEGUARD AI
              </p>
              <p className="truncate text-[10px] font-medium uppercase tracking-wider text-[#1D4E89]">
                Financial Crime Desk
              </p>
            </div>
          )}
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="flex h-7 w-7 items-center justify-center rounded border border-[#E5E3DE] text-[#555B66] hover:bg-[#F7F6F3]"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        <nav className="flex-1 space-y-0.5 p-2" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                title={collapsed ? item.label : undefined}
                className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-[13px] font-medium transition-colors ${
                  active
                    ? "bg-[#EEF3F9] text-[#1D4E89]"
                    : "text-[#555B66] hover:bg-[#F7F6F3] hover:text-[#181A1F]"
                } ${collapsed ? "justify-center" : ""}`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="border-t border-[#E5E3DE] p-3 text-[11px] leading-relaxed text-[#767D89]">
            <p className="font-medium text-[#555B66]">Local Workstation Mode</p>
            <p className="mt-0.5">No auth/TLS. Scores are uncalibrated triage rankings.</p>
          </div>
        )}
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between gap-4 border-b border-[#E5E3DE] bg-white px-6">
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold text-[#181A1F]">
              {PAGE_TITLES[activePage]}
            </h1>
          </div>
          <div className="flex shrink-0 items-center gap-2.5 text-xs">
            <span className="hidden rounded border border-[#E5E3DE] bg-[#F7F6F3] px-2 py-1 font-medium text-[#555B66] sm:inline-flex">
              nfpc-phase1 · INR
            </span>
            {activeModelId && (
              <span className="mono hidden rounded border border-[#E5E3DE] bg-[#F7F6F3] px-2 py-1 text-[11px] text-[#555B66] md:inline-flex">
                {activeModelId}
              </span>
            )}
            <span className={`inline-flex items-center rounded border px-2 py-1 font-medium ${statusStyles[apiStatus]}`}>
              {statusText[apiStatus]}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-6">{children}</main>
      </div>
    </div>
  );
}
