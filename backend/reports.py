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


def build_structured_evidence_summary(
    feat_row: dict[str, Any],
    pop_stats: dict[str, dict[str, float]],
    model_score: float | None,
    prediction_source: str | None,
) -> dict[str, Any]:
    """Separate real measured account signals into positive risk, counter, and missing evidence."""
    positive: list[dict[str, str]] = []
    counter: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []

    has_tx = bool(int(feat_row.get("has_tx") or 0))
    tx_cnt = int(feat_row.get("tx_cnt") or 0)

    def _ctx(col: str, unit: str) -> str:
        med = pop_stats.get(col, {}).get("median")
        p90 = pop_stats.get(col, {}).get("p90")
        if med is None and p90 is None:
            return "Population reference unavailable"
        return f"Pop. median: {_fmt_num(med, unit)} | 90th pct: {_fmt_num(p90, unit)}"

    if has_tx:
        # Positive risk evidence (measured vs p90)
        pos_checks = (
            (
                "distinct_cp_cnt",
                "High counterparty breadth",
                "CPs",
                "Many distinct counterparties can reflect fan-in/fan-out conduit activity "
                "or legitimate high-volume merchant/payroll flows.",
            ),
            (
                "two_hop_peer_acct_cnt",
                "Elevated 2-hop shared-counterparty reach",
                "accts",
                "Sharing counterparties with many other accounts may indicate coordinated "
                "network overlap or shared popular merchants/UPI hubs.",
            ),
            (
                "rapid_pass_through_cnt",
                "Rapid pass-through debits (24h)",
                "txns",
                "Frequent debits shortly after credits suggest pass-through velocity; "
                "verify whether inflows represent legitimate salary or commercial clearing.",
            ),
            (
                "near_50k_structuring_share",
                "Elevated INR 40k-50k band share",
                "ratio",
                "High concentration just below INR 50,000 can indicate threshold avoidance "
                "or routine rent/vendor payments.",
            ),
            (
                "post_dormancy_90d_max_tx_7d",
                "Reactivation burst after >=90d inactivity",
                "txns",
                "Sudden activity spikes after prolonged dormancy can reflect account takeover, "
                "mule activation, or seasonal usage.",
            ),
            (
                "cp_hhi",
                "High counterparty concentration (HHI)",
                "index",
                "Heavy reliance on one or two counterparties concentrates flow risk "
                "(e.g., single-source funneling or single-employer payroll).",
            ),
        )
        for col, title, unit, relevance in pos_checks:
            val = feat_row.get(col)
            p90 = pop_stats.get(col, {}).get("p90")
            if val is not None and p90 is not None and float(val) >= float(p90) and float(val) > 0:
                positive.append({
                    "title": title,
                    "detail": (
                        f"Observed {_fmt_num(val, unit)} at or above "
                        "population 90th percentile."
                    ),
                    "metric_label": col,
                    "metric_value": _fmt_num(val, unit),
                    "comparison_context": _ctx(col, unit),
                    "relevance": relevance,
                    "fact_type": "measured",
                })

        # Counter-evidence (measured signals that reduce/contextualise suspicion)
        tenure = feat_row.get("rel_tenure_years")
        if tenure is not None and float(tenure) >= 3.0:
            counter.append({
                "title": "Established customer relationship tenure",
                "detail": f"Customer relationship tenure is {float(tenure):.1f} years.",
                "metric_label": "rel_tenure_years",
                "metric_value": f"{float(tenure):.1f} yrs",
                "comparison_context": "Threshold: >= 3.0 years",
                "relevance": (
                    "Long-standing customer relationships are less typical of newly opened "
                    "throwaway mule accounts, though established accounts can still be compromised."
                ),
                "fact_type": "measured",
            })

        repeat_share = feat_row.get("repeat_cp_tx_share")
        if repeat_share is not None and float(repeat_share) >= 0.40 and tx_cnt >= 10:
            counter.append({
                "title": "Consistent repeat counterparty relationships",
                "detail": (
                    f"{float(repeat_share) * 100:.1f}% of transactions occur with repeat "
                    "counterparties across observed history."
                ),
                "metric_label": "repeat_cp_tx_share",
                "metric_value": _fmt_num(repeat_share, "ratio"),
                "comparison_context": f"Observed across {tx_cnt:,} transactions",
                "relevance": (
                    "Recurring counterparties are consistent with regular bills, payroll, or "
                    "established trade rather than one-off anonymous transfers."
                ),
                "fact_type": "measured",
            })

        pt_cnt = feat_row.get("rapid_pass_through_cnt")
        if pt_cnt is not None and int(pt_cnt) == 0 and tx_cnt >= 10:
            counter.append({
                "title": "No rapid 24h pass-through debits observed",
                "detail": "Zero rapid pass-through debit events across active transactions.",
                "metric_label": "rapid_pass_through_cnt",
                "metric_value": "0 txns",
                "comparison_context": _ctx("rapid_pass_through_cnt", "txns"),
                "relevance": (
                    "Absence of immediate credit-then-debit pass-through reduces classic "
                    "conduit mule likelihood."
                ),
                "fact_type": "measured",
            })

        near50 = feat_row.get("near_50k_structuring_share")
        if near50 is not None and float(near50) < 0.05 and tx_cnt >= 10:
            counter.append({
                "title": "Low near-50k INR band concentration",
                "detail": (
                    f"Only {float(near50) * 100:.1f}% of transactions fall in "
                    "the INR 40k-50k band."
                ),
                "metric_label": "near_50k_structuring_share",
                "metric_value": _fmt_num(near50, "ratio"),
                "comparison_context": _ctx("near_50k_structuring_share", "ratio"),
                "relevance": "Does not exhibit threshold-splitting concentration below INR 50,000.",
                "fact_type": "measured",
            })

        kyc_val = str(feat_row.get("kyc_compliant") or "").strip().upper()
        if kyc_val in ("1", "Y", "YES", "TRUE"):
            counter.append({
                "title": "KYC compliant customer record",
                "detail": "Customer profile is marked KYC-compliant in NFPC metadata.",
                "metric_label": "kyc_compliant",
                "metric_value": f"Yes ({kyc_val})",
                "comparison_context": "Account metadata flag",
                "relevance": (
                    "Reduces unverified-identity risk, though KYC-compliant accounts "
                    "can still be recruited as mules."
                ),
                "fact_type": "measured",
            })

    if model_score is not None:
        target_bucket = positive if model_score >= 0.5 else counter
        target_bucket.append({
            "title": (
                "Elevated uncalibrated ML ranking score"
                if model_score >= 0.5
                else "Low-to-moderate uncalibrated ML ranking score"
            ),
            "detail": (
                f"Model score is {model_score:.4f} (source: {prediction_source or 'unknown'}). "
                "Uncalibrated ranking signal only — not a fraud probability."
            ),
            "metric_label": "model_score",
            "metric_value": f"{model_score:.4f}",
            "comparison_context": f"Source: {prediction_source or 'n/a'} (uncalibrated)",
            "relevance": (
                "Summarises 114-feature gradient-boosted ranking relative to "
                "training cohort."
            ),
            "fact_type": "interpretation",
        })

    # Missing or insufficient evidence
    if not has_tx:
        missing.append({
            "title": "Zero transaction history in NFPC window",
            "detail": (
                "Account has 0 recorded transactions; behavioural, flow, and "
                "counterparty indicators are unavailable."
            ),
            "metric_label": "tx_cnt",
            "metric_value": "0 txns",
            "comparison_context": _ctx("tx_cnt", "txns"),
            "relevance": "Any score relies strictly on static account and customer metadata.",
            "fact_type": "measured",
        })
    elif tx_cnt < 5:
        missing.append({
            "title": "Sparse transaction history (<5 transactions)",
            "detail": (
                f"Only {tx_cnt} transaction(s) recorded; ratios and concentration "
                "indices have high variance."
            ),
            "metric_label": "tx_cnt",
            "metric_value": f"{tx_cnt} txns",
            "comparison_context": _ctx("tx_cnt", "txns"),
            "relevance": (
                "Insufficient behavioural history for reliable velocity or "
                "pattern inference."
            ),
            "fact_type": "measured",
        })

    if int(feat_row.get("kyc_before_open_flag") or 0) == 1:
        missing.append({
            "title": "KYC timestamp precedes account opening",
            "detail": "Source metadata records KYC date earlier than account_opening_date.",
            "metric_label": "kyc_before_open_flag",
            "metric_value": "Flagged (1)",
            "comparison_context": "Metadata chronology check",
            "relevance": (
                "Common in legacy migrations or relationship-level KYC; limits "
                "onboarding-age certainty."
            ),
            "fact_type": "measured",
        })

    missing.append({
        "title": "Ground-truth suspicious time intervals unavailable",
        "detail": (
            "NFPC Phase 1 labels omit suspicious_start and suspicious_end timestamps; "
            "features reflect full-window aggregation (2020-2025)."
        ),
        "metric_label": "temporal_iou_labels",
        "metric_value": "Unavailable",
        "comparison_context": "Dataset-wide limitation",
        "relevance": "Investigators must verify exact compromise dates in core banking logs.",
        "fact_type": "measured",
    })

    return {
        "positive_risk_evidence": positive,
        "counter_evidence": counter,
        "missing_or_insufficient_evidence": missing,
        "note": (
            "Evidence categories separate observed indicators and uncalibrated model outputs "
            "to support human review. Neither positive signals nor model scores prove guilt."
        ),
    }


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

    ev_sum = report.get("evidence_summary")
    if isinstance(ev_sum, dict):
        for sec_key, sec_title in (
            ("positive_risk_evidence", "Positive Risk Evidence"),
            ("counter_evidence", "Counter-Evidence (Mitigating Context)"),
            ("missing_or_insufficient_evidence", "Missing or Insufficient Evidence"),
        ):
            lines.extend(["", f"### {sec_title}"])
            sec_items = ev_sum.get(sec_key) or []
            if sec_items:
                for it in sec_items:
                    lines.append(
                        f"- **{it['title']}** (`{it['metric_label']}` = `{it['metric_value']}` "
                        f"| {it['comparison_context']}): {it['detail']} "
                        f"*Relevance: {it['relevance']}*"
                    )
            else:
                lines.append("- None recorded.")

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
