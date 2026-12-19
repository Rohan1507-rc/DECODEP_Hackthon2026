import { useState } from "react";
import { HelpCircle } from "lucide-react";

export const GLOSSARY: Record<string, { term: string; short: string }> = {
  "pr-auc": {
    term: "PR-AUC",
    short:
      "Measures how well the model surfaces true positive mule accounts while limiting false positives — especially important when mules are rare (~1.1%).",
  },
  "roc-auc": {
    term: "ROC-AUC",
    short:
      "Measures overall ranking separation between positive and negative accounts across all thresholds (0.5 = random, 1.0 = perfect separation).",
  },
  loao: {
    term: "LOAO (Leave-One-Account-Out)",
    short:
      "Compares an account against similar peers after strictly removing the account itself from the peer median and spread, preventing self-influence.",
  },
  "pass-through": {
    term: "Pass-through ratio",
    short:
      "Share of incoming funds followed by outgoing transfers within a chosen window (e.g., 24h). Reflects temporal proximity only — not proof of identical funds moving.",
  },
  "connected-component": {
    term: "Connected component",
    short:
      "A group of accounts linked together through shared-counterparty relationships. Candidates for analyst review, never proof of a crime ring.",
  },
  uncalibrated: {
    term: "Uncalibrated model score",
    short:
      "A relative ranking signal (higher = review sooner) from a class-weighted classifier — NOT a confirmed probability of fraud or guilt.",
  },
  "cv-oof": {
    term: "cv_oof vs frozen_baseline_v1",
    short:
      "Training accounts show strictly out-of-fold validation scores (cv_oof); unlabelled test accounts show frozen-model predictions (frozen_baseline_v1). Never mixed.",
  },
  occlusion: {
    term: "Grouped feature occlusion",
    short:
      "Measures how much the model score shifts when an entire domain group (e.g., Channels or Amounts) is replaced with training-population medians/modes.",
  },
  bipartite: {
    term: "Bipartite graph (ACCT ↔ CP)",
    short:
      "Two strictly separate node types: bank accounts (ACCT_*) and external/pseudo counterparties (CP_*). Counterparties are never treated as bank accounts.",
  },
};

export function GlossaryTip({ id, label }: { id: keyof typeof GLOSSARY; label?: string }) {
  const [open, setOpen] = useState(false);
  const entry = GLOSSARY[id];
  if (!entry) return null;

  return (
    <span
      className="relative inline-flex items-center align-middle"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        onBlur={() => setOpen(false)}
        aria-label={`Explain ${label ?? entry.term}`}
        className="ml-1 inline-flex items-center gap-0.5 rounded px-0.5 text-[#315EFB] hover:bg-[#EEF2FF] focus:outline-none focus:ring-2 focus:ring-[#315EFB]/30"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-40 mb-1.5 w-64 -translate-x-1/2 rounded-md border border-[#C7D2FE] bg-white p-2.5 text-left text-[11px] font-normal leading-relaxed text-[#171923] shadow-md"
        >
          <span className="block font-semibold text-[#315EFB]">{entry.term}</span>
          <span className="mt-0.5 block text-[#444A54]">{entry.short}</span>
        </span>
      )}
    </span>
  );
}
