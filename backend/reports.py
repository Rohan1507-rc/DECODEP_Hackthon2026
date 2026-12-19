"""Evidence builder and safe report exporters (JSON, Markdown, formula-safe CSV).

Strictly separates measured DuckDB facts from derived model/rule interpretations
and never claims that a flagged account is engaged in criminal activity.
"""

from __future__ import annotations

import csv
import io
from typing import Any

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

KEY_FEATURE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("tx_cnt", "Transaction Count", "Activity", "txns"),
    ("active_days", "Active Days", "Activity", "days"),
    ("gross_credit_inr", "Gross Credit Volume", "Cashflow", "INR"),
    ("gross_debit_inr", "Gross Debit Volume", "Cashflow", "INR"),
    ("net_cashflow_inr", "Net Cashflow (incl. reversals)", "Cashflow", "INR"),
    ("reversal_cnt", "Reversal Transactions", "Reversals", "txns"),
    ("reversal_share", "Reversal Share", "Reversals", "ratio"),
    ("amt_median_inr", "Median Transfer Amount", "Amounts", "INR"),
    ("amt_p95_inr", "95th Percentile Amount", "Amounts", "INR"),
    ("near_50k_structuring_share", "Near-50k INR Band Share", "Structuring", "ratio"),
    ("round_10k_share", "Round 10k INR Share", "Amounts", "ratio"),
    ("max_tx_1d", "Peak 24h Transaction Count", "Velocity", "txns"),
    ("max_tx_7d", "Peak 7d Transaction Count", "Velocity", "txns"),
    ("rapid_pass_through_cnt", "Rapid Pass-Through Debits (24h)", "Velocity", "txns"),
    ("max_gap_days", "Longest Inactivity Gap", "Dormancy", "days"),
    ("post_dormancy_90d_max_tx_7d", "Peak 7d Burst After 90d Gap", "Dormancy", "txns"),
    ("distinct_cp_cnt", "Distinct Counterparties", "Network", "CPs"),
    ("cp_hhi", "Counterparty Concentration (HHI)", "Network", "index"),
    ("shared_cp_cnt", "Shared Counterparties (>1 acct)", "Network", "CPs"),
    ("two_hop_peer_acct_cnt", "2-Hop Connected Peer Accounts", "Network", "accts"),
    ("upi_tx_share", "UPI Channel Share", "Channels", "ratio"),
    ("night_tx_share", "Off-Hours (00–05) Share", "Timing", "ratio"),
)

STANDARD_LIMITATIONS: list[str] = [
    "Model scores are UNCALIBRATED ranking outputs from a class-weighted "
    "HistGradientBoostingClassifier, NOT probabilities or proof of criminal activity.",
    "Evaluation metrics (e.g., 5-fold customer-grouped ROC-AUC 0.9001 / PR-AUC 0.5954) "
    "measure cohort ranking quality and are NOT individual account confidence scores.",
    "Training-split accounts display strictly out-of-fold (cv_oof) scores; unlabelled "
    "test accounts display frozen_baseline_v1 scores. Scores from different sources "
    "should be reviewed separately.",
    "NFPC Phase 1 labels are noisy and omit suspicious_start/suspicious_end intervals; "
    "temporal IoU cannot be evaluated locally.",
    "This system is a local single-investigator triage workbench (no auth/RBAC/TLS). "
    "Human review and bank-system verification are required before any escalation.",
]


def _fmt_num(val: Any, unit: str) -> str:
    if val is None:
        return "n/a"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if unit == "INR":
        return f"INR {num:,.2f}"
    if unit == "ratio":
        return f"{num * 100:.1f}%"
    if unit == "days":
        return f"{num:,.1f} d"
    if unit == "index":
        return f"{num:.3f}"
    return f"{num:,.0f}"


def build_evidence_statements(
    feat_row: dict[str, Any],
    pop_stats: dict[str, dict[str, float]],
    model_score: float | None,
    prediction_source: str | None,
) -> list[dict[str, str]]:
    """Return clearly tagged measured facts vs cautious investigative interpretations."""
    items: list[dict[str, str]] = []
    has_tx = bool(int(feat_row.get("has_tx") or 0))
    if not has_tx:
        items.append({
            "title": "Zero transaction history observed",
            "detail": (
                "No transactions exist for this account in the NFPC window. "
                "Model scoring relies solely on static safe account and customer metadata."
            ),
            "fact_type": "measured",
            "severity": "info",
        })
        return items

    def check_p90(col: str, title: str, unit: str, interpret: str) -> None:
        val = feat_row.get(col)
        p90 = pop_stats.get(col, {}).get("p90")
        med = pop_stats.get(col, {}).get("median")
        if val is None or p90 is None:
            return
        if float(val) >= float(p90) and float(val) > 0:
            items.append({
                "title": title,
                "detail": (
                    f"Measured {_fmt_num(val, unit)} vs population median "
                    f"{_fmt_num(med, unit)} (90th pct: {_fmt_num(p90, unit)})."
                ),
                "fact_type": "measured",
                "severity": "elevated",
            })
            items.append({
                "title": f"Review note: {title}",
                "detail": interpret,
                "fact_type": "interpretation",
                "severity": "info",
            })

    check_p90(
        "distinct_cp_cnt",
        "High distinct counterparty count",
        "CPs",
        "Elevated counterparty breadth can occur in legitimate merchants or payroll "
        "accounts as well as fan-in/fan-out conduits. "
        "Inspect counterparty reuse in Network Explorer.",
    )
    check_p90(
        "two_hop_peer_acct_cnt",
        "High 2-hop shared-counterparty reach",
        "accts",
        "Sharing counterparties with many other accounts is common for popular merchants "
        "and UPI hubs, but may also indicate coordinated mule rings.",
    )
    check_p90(
        "near_50k_structuring_share",
        "Elevated INR 40k–50k transaction share",
        "ratio",
        "Concentrated transfers below INR 50,000 warrant manual review against stated "
        "customer profile; legitimate rent or supplier invoices can share this band.",
    )
    check_p90(
        "rapid_pass_through_cnt",
        "Frequent rapid pass-through debits (within 24h)",
        "txns",
        "Matched inflows and outflows within 24 hours suggest pass-through behaviour; "
        "verify whether funds represent genuine salary disbursement or commercial clearing.",
    )
    check_p90(
        "post_dormancy_90d_max_tx_7d",
        "Activity burst following >=90-day inactivity",
        "txns",
        "Reactivation bursts after prolonged dormancy can reflect account takeover or "
        "seasonal usage; check transaction channel and timing.",
    )
    rev_cnt = int(feat_row.get("reversal_cnt") or 0)
    if rev_cnt > 0:
        rev_share = feat_row.get("reversal_share")
        items.append({
            "title": "Negative reversal entries present",
            "detail": (
                f"Observed {rev_cnt} reversal row(s) ({_fmt_num(rev_share, 'ratio')} of "
                f"account transactions), preserved separately from gross flows."
            ),
            "fact_type": "measured",
            "severity": "info",
        })

    if model_score is not None:
        tier = "high triage priority" if model_score >= 0.8 else (
            "elevated triage priority" if model_score >= 0.5 else "lower triage priority"
        )
        items.append({
            "title": f"Model ranking summary ({tier})",
            "detail": (
                f"Uncalibrated model score is {model_score:.4f} "
                f"(source: {prediction_source or 'unknown'}). "
                "This score prioritises manual review only and does not prove wrongdoing."
            ),
            "fact_type": "interpretation",
            "severity": "high" if model_score >= 0.8 else (
                "elevated" if model_score >= 0.5 else "info"
            ),
        })
    return items


def csv_safe_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection prefixes on CSV exports."""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def render_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# MULEGUARD AI — Investigation Report: {report['account_id']}",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Operating Mode:** {report.get('operating_mode', 'NFPC RESEARCH')}",
        f"- **Dataset:** {report['dataset_id']} "
        f"(fingerprint: `{report.get('dataset_fingerprint') or 'n/a'}`)",
        f"- **Run ID:** `{report.get('run_id') or 'none'}`",
        f"- **Model:** `{report.get('model_id') or 'none'}` "
        f"v{report.get('model_version') or 'n/a'}",
        f"- **Feature Version:** `{report.get('feature_version') or 'n/a'}`",
        f"- **Evaluation Split:** {report['split_role']}",
        f"- **Prediction Source:** `{report.get('prediction_source') or 'n/a'}`",
        f"- **{report['score_display_label']}:** "
        + (f"`{report['model_score']:.4f}`" if report.get("model_score") is not None else "n/a"),
        f"- **Case Status:** `{report['case']['status']}`",
        "",
        "## Evidence (Measured Facts vs Interpretations)",
    ]
    if report["evidence"]:
        for ev in report["evidence"]:
            tag = "MEASURED FACT" if ev["fact_type"] == "measured" else "INTERPRETATION"
            lines.append(f"- **[{tag}] {ev['title']}:** {ev['detail']}")
    else:
        lines.append("- No notable evidence flags recorded.")

    lines.extend(["", "## Key Measured Account Features (vs Population)", "",
                  "| Feature | Measured Value | Pop. Median | Pop. 90th Pct |",
                  "|---|---:|---:|---:|"])
    for f in report["feature_comparisons"]:
        lines.append(
            f"| {f['label']} (`{f['feature']}`) | {_fmt_num(f['value'], f['unit'])} "
            f"| {_fmt_num(f['population_median'], f['unit'])} "
            f"| {_fmt_num(f['population_p90'], f['unit'])} |"
        )

    lines.extend([
        "",
        "## Top Connected Counterparties (Bipartite)",
        "",
        "| Counterparty | Direction | Txns | Gross Credit (INR) "
        "| Gross Debit (INR) | Reversals | Shared Accts |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    if report["top_counterparties"]:
        for cp in report["top_counterparties"]:
            lines.append(
                f"| `{cp['counterparty_id']}` | {cp['direction']} | {cp['txn_count']} "
                f"| {cp['gross_credit_inr']:,.2f} | {cp['gross_debit_inr']:,.2f} "
                f"| {cp['reversal_count']} | {cp['shared_account_count']} |"
            )
    else:
        lines.append("| None | — | 0 | 0.00 | 0.00 | 0 | 0 |")

    lines.extend(["", "## Investigator Notes"])
    if report["notes"]:
        for n in report["notes"]:
            lines.append(f"- **{n['created_at']} ({n['author']}):** {n['body']}")
    else:
        lines.append("- No investigator notes recorded.")

    if report.get("case_history"):
        lines.extend([
            "",
            "## Investigation Activity History (Local SQLite — Not an Immutable Audit Log)",
        ])
        for ev in report["case_history"]:
            lines.append(
                f"- `{ev['created_at']}` **[{ev['event_type']}]** {ev['summary']}"
            )

    lines.extend(["", "## Model Limitations & Disclaimers"])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


def render_report_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "key", "value", "extra"])
    meta_rows = [
        ("meta", "account_id", report["account_id"], ""),
        ("meta", "dataset_id", report["dataset_id"], report.get("dataset_fingerprint") or ""),
        ("meta", "run_id", report.get("run_id") or "", ""),
        ("meta", "model_id", report.get("model_id") or "", report.get("model_version") or ""),
        ("meta", "prediction_source", report.get("prediction_source") or "", ""),
        ("meta", "split_role", report["split_role"], ""),
        ("meta", "model_score_uncalibrated", report.get("model_score"), ""),
        ("meta", "case_status", report["case"]["status"], ""),
    ]
    for r in meta_rows:
        writer.writerow([csv_safe_cell(x) for x in r])
    for f in report["feature_comparisons"]:
        writer.writerow([
            csv_safe_cell("feature"),
            csv_safe_cell(f["feature"]),
            csv_safe_cell(f["value"]),
            csv_safe_cell(f"pop_median={f['population_median']};pop_p90={f['population_p90']}"),
        ])
    for ev in report["evidence"]:
        writer.writerow([
            csv_safe_cell(f"evidence_{ev['fact_type']}"),
            csv_safe_cell(ev["title"]),
            csv_safe_cell(ev["detail"]),
            csv_safe_cell(ev["severity"]),
        ])
    for cp in report["top_counterparties"]:
        writer.writerow([
            csv_safe_cell("counterparty"),
            csv_safe_cell(cp["counterparty_id"]),
            csv_safe_cell(cp["txn_count"]),
            csv_safe_cell(
                f"dir={cp['direction']};credit={cp['gross_credit_inr']};"
                f"debit={cp['gross_debit_inr']};shared_accts={cp['shared_account_count']}"
            ),
        ])
    for n in report["notes"]:
        writer.writerow([
            csv_safe_cell("note"),
            csv_safe_cell(n["created_at"]),
            csv_safe_cell(n["body"]),
            csv_safe_cell(n["author"]),
        ])
    return buf.getvalue()
