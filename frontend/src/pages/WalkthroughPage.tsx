import { useState } from "react";
import { ArrowLeft, ArrowRight, CheckCircle2, Compass } from "lucide-react";
import type { PageId } from "../api/types";
import { Card } from "../components/intelUi";

interface Step {
  num: number;
  title: string;
  tagline: string;
  plainSummary: string;
  verifiedFact: string;
  ctaLabel: string;
  ctaPage: PageId;
  demoHint?: string;
}

const STEPS: Step[] = [
  {
    num: 1,
    title: "The Problem",
    tagline: "Why scoring single transfers misses coordinated money-mule rings",
    plainSummary:
      "Money mules move illicit funds across networks of accounts that look ordinary when each transfer is inspected alone. Investigators need both account-level risk rankings and visibility into shared-counterparty structure — without drowning legitimate high-volume customers in false alarms.",
    verifiedFact:
      "Only 263 of 24,023 training accounts (1.095%) are labelled mules — a needle-in-a-haystack triage problem.",
    ctaLabel: "See Overview Dashboard",
    ctaPage: "overview",
  },
  {
    num: 2,
    title: "The Dataset",
    tagline: "Real National Fraud Prevention Challenge (NFPC) Phase 1 ledger",
    plainSummary:
      "All metrics, charts, and graphs run directly on real NFPC Phase 1 data cached locally in DuckDB and Parquet — zero fake dashboard data. Accounts (ACCT_*) and external/pseudo counterparties (CP_*) stay strictly distinct in a bipartite graph.",
    verifiedFact:
      "7,424,845 transactions · 40,038 accounts (433 zero-tx preserved) · 101,837 counterparties · 36,527 reversals separated.",
    ctaLabel: "Inspect Dataset Management",
    ctaPage: "datasets",
  },
  {
    num: 3,
    title: "Account Detection",
    tagline: "Leakage-safe baseline ranking with strict population separation",
    plainSummary:
      "A class-weighted HistGradientBoostingClassifier ranks accounts using 114 leakage-safe features (post-outcome fields like freeze dates and alert reasons are quarantined). Training accounts display out-of-fold validation scores (cv_oof); unlabelled test accounts display frozen-model predictions (frozen_baseline_v1).",
    verifiedFact:
      "Pooled cv_oof: ROC-AUC 0.8991 · PR-AUC 0.5901 · Top 1% review budget captures 60.84% of training mules (60.9× lift).",
    ctaLabel: "Open Detection Centre",
    ctaPage: "detection",
  },
  {
    num: 4,
    title: "Behavioural Intelligence",
    tagline: "Peer-relative indicators that avoid penalising normal high volume",
    plainSummary:
      "Rather than flagging busy customers blindly, MULEGUARD compares each account to similar peers using exact Leave-One-Account-Out (LOAO) robust MAD z-scores, dormancy/reactivation tracking, monthly burst ratios, and configurable amount bands.",
    verifiedFact:
      "distinct_cp_branch_z alone achieves 0.7974 univariate AUC (10.08× enrichment at ≥2.0), whereas high tx count alone is 0.66×.",
    ctaLabel: "Explore Intelligence Overview",
    ctaPage: "intelligence",
  },
  {
    num: 5,
    title: "Transaction Flow Intelligence",
    tagline: "Pass-through proximity windows and holding-time gaps (no fund-tracing claims)",
    plainSummary:
      "Evaluates 1h, 24h, and 168h strictly-prior-credit proximity windows, reversal-separated cashflows, and counterparty concentration shifts — pairing real credit and debit TXN_* IDs transparently while clearly noting single-entry ledger limits.",
    verifiedFact:
      "24h pass-through AUC 0.7087 (3.19× at ≥0.70); 168h AUC 0.7192 (3.35×). Median active holding gap: 603.2 min.",
    ctaLabel: "Open Flow & Evidence Lab",
    ctaPage: "flow-evidence",
    demoHint: "Try ACCT_044172 across the Transaction Flow Explorer tab.",
  },
  {
    num: 6,
    title: "Coordinated Network Discovery",
    tagline: "High-precision shared-counterparty clusters for analyst triage",
    plainSummary:
      "Two accounts sharing 1 counterparty happen constantly by chance. Raising the sparse backbone to ≥3 shared counterparties isolates compact, reproducible candidate clusters with temporal co-activity tracking and branch concentration — never falsely claiming proven criminal rings.",
    verifiedFact:
      "At ≥3 shared CP: 51 clusters, Louvain stability ARI 1.0000, top-20 hold 16/35 (45.7%) training mules (perm p = 0.00899).",
    ctaLabel: "Open Coordinated Networks",
    ctaPage: "coordinated-networks",
    demoHint: "Try COMP_00001 (7 accounts, 7 shared CPs, density 1.0).",
  },
  {
    num: 7,
    title: "Evidence & Explainability",
    tagline: "Separating facts, indicators, model outputs, and cautious notes",
    plainSummary:
      "Every finding in explain_v2 carries a deterministic SHA-256 evidence ID, data source, limitation note, and one of 5 provenance tags (OBSERVED_FACT, COMPUTED_INDICATOR, MODEL_OUTPUT, ANALYTICAL_INTERPRETATION, DATA_QUALITY_WARNING). Grouped occlusion reveals which feature domains shifted the uncalibrated score.",
    verifiedFact:
      "10/10 top cv_oof accounts carry real traceable TXN_* IDs, live occlusion attributions, and all 4 core evidence types.",
    ctaLabel: "Inspect Evidence & Occlusion",
    ctaPage: "flow-evidence",
    demoHint: "Try ACCT_044172 → Evidence & Occlusion + Evidence Timeline.",
  },
  {
    num: 8,
    title: "Investigation Reports",
    tagline: "End-to-end analyst workflow with human review and safe exports",
    plainSummary:
      "Investigators can review individual account dossiers, inspect bounded 1–2 hop bipartite subgraphs (≤250 nodes), record case notes and review statuses in SQLite, compare candidate clusters side-by-side, and export formula-safe CSV, JSON, or Markdown reports.",
    verifiedFact:
      "Local workstation mode (no auth/TLS). All model scores are uncalibrated triage rankings requiring human verification.",
    ctaLabel: "Open Investigation Reports",
    ctaPage: "reports",
  },
];

export function WalkthroughPage({
  onNavigate,
  onInspectDemoAccount,
}: {
  onNavigate: (page: PageId) => void;
  onInspectDemoAccount: (accountId: string) => void;
}) {
  const [idx, setIdx] = useState(0);
  const step = STEPS[idx];

  return (
    <div className="space-y-6">
      <div className="rounded-md border border-[#C7D2FE] bg-[#EEF2FF] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <Compass className="mt-0.5 h-5 w-5 shrink-0 text-[#315EFB]" />
            <div>
              <h2 className="text-base font-semibold text-[#171923]">
                Start Here — 8-Step Platform Guide
              </h2>
              <p className="mt-0.5 text-xs text-[#444A54]">
                A quick guided tour for hackathon judges, banking reviewers, and technical
                evaluators. Every number shown comes from verified NFPC Phase 1 artifacts.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <button
              type="button"
              onClick={() => onInspectDemoAccount("ACCT_044172")}
              className="rounded border border-[#315EFB] bg-white px-3 py-1.5 font-medium text-[#315EFB] hover:bg-[#E0E7FF]"
            >
              Demo Account: ACCT_044172
            </button>
            <button
              type="button"
              onClick={() => onNavigate("coordinated-networks")}
              className="rounded bg-[#315EFB] px-3 py-1.5 font-medium text-white hover:bg-[#2448D8]"
            >
              Demo Cluster: COMP_00001
            </button>
          </div>
        </div>
      </div>

      {/* Step progress rail */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
        {STEPS.map((s, i) => {
          const active = i === idx;
          const done = i < idx;
          return (
            <button
              key={s.num}
              type="button"
              onClick={() => setIdx(i)}
              className={`rounded-md border px-2.5 py-2 text-left text-xs transition-colors ${
                active
                  ? "border-[#315EFB] bg-[#EEF2FF] font-semibold text-[#315EFB]"
                  : done
                    ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#0D7A5F]"
                    : "border-[#E8EBF0] bg-white text-[#697386] hover:bg-[#F8F9FB]"
              }`}
            >
              <span className="flex items-center justify-between text-[10px] uppercase tracking-wide">
                <span>Step {s.num}</span>
                {done && <CheckCircle2 className="h-3 w-3" />}
              </span>
              <span className="mt-0.5 block truncate">{s.title}</span>
            </button>
          );
        })}
      </div>

      <Card title={`Step ${step.num} of ${STEPS.length} — ${step.title}`} subtitle={step.tagline}>
        <p className="text-sm leading-relaxed text-[#2C313A]">{step.plainSummary}</p>

        <div className="mt-4 rounded-md border border-[#E8EBF0] bg-[#F8F9FB] px-4 py-3 text-xs">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[#697386]">
            Verified NFPC Evidence
          </p>
          <p className="mono mt-1 font-medium text-[#171923]">{step.verifiedFact}</p>
          {step.demoHint && (
            <p className="mt-1.5 text-[#315EFB]">Suggested stop: {step.demoHint}</p>
          )}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[#E8EBF0] pt-4">
          <div className="flex gap-2">
            <button
              type="button"
              disabled={idx === 0}
              onClick={() => setIdx((i) => Math.max(0, i - 1))}
              className="inline-flex items-center gap-1 rounded border border-[#E8EBF0] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB] disabled:opacity-40"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Previous
            </button>
            <button
              type="button"
              disabled={idx === STEPS.length - 1}
              onClick={() => setIdx((i) => Math.min(STEPS.length - 1, i + 1))}
              className="inline-flex items-center gap-1 rounded border border-[#E8EBF0] bg-white px-3 py-1.5 text-xs font-medium text-[#171923] hover:bg-[#F8F9FB] disabled:opacity-40"
            >
              Next <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <button
            type="button"
            onClick={() => onNavigate(step.ctaPage)}
            className="rounded bg-[#315EFB] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#2448D8]"
          >
            {step.ctaLabel} →
          </button>
        </div>
      </Card>

      <Card
        title="Plain-English Terminology Quick Reference"
        subtitle="Key terms used across MULEGUARD AI for non-technical and technical reviewers"
      >
        <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-3">
          {[
            ["Uncalibrated Model Score", "Ranking signal (higher = review sooner), NOT a probability of criminal activity."],
            ["cv_oof vs frozen_baseline_v1", "Training out-of-fold validation scores vs unlabelled test predictions; never blended."],
            ["PR-AUC", "Measures positive-case capture while limiting false alarms under rare (~1.1%) prevalence."],
            ["LOAO Peer Comparison", "Leave-One-Account-Out robust median/MAD comparison excluding the evaluated account itself."],
            ["Pass-Through Ratio", "Outgoing value following prior incoming value within a window — proximity only, not fund tracing."],
            ["Connected Component", "Accounts joined via shared counterparties — candidates for review, not proven crime rings."],
          ].map(([k, v]) => (
            <div key={k} className="rounded border border-[#E8EBF0] bg-[#F8F9FB] p-3">
              <p className="font-semibold text-[#171923]">{k}</p>
              <p className="mt-1 leading-relaxed text-[#697386]">{v}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
