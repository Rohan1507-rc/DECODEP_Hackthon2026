"""Evidence & Explainability v2 Engine for MULEGUARD AI (Phase 5A).

Produces structured, deterministic, audit-ready explanations for both individual
accounts and candidate shared-counterparty clusters.

Core guarantees:
1. Strict 5-value `EvidenceType` taxonomy separating observed facts, computed
   indicators, model outputs, analytical interpretations, and data quality
   warnings.
2. Deterministic SHA-256 `evidence_id` derived solely from `(subject_id,
   evidence_type, method, canonical key payload)` — running twice yields
   byte-identical evidence IDs.
3. Zero fabricated transaction IDs or counterfactual claims.
4. Zero-dependency grouped feature-occlusion attribution on frozen `.joblib`
   bundles (read-only `transform` + `predict_proba`, zero `.fit()` calls).
5. Strict separation of `cv_oof` vs `frozen_baseline_v1` prediction sources and
   explicit `"MODEL SCORE (UNCALIBRATED)"` labeling.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd


class EvidenceType(StrEnum):
    """Strict provenance classification for every generated finding."""

    OBSERVED_FACT = "OBSERVED_FACT"
    COMPUTED_INDICATOR = "COMPUTED_INDICATOR"
    MODEL_OUTPUT = "MODEL_OUTPUT"
    ANALYTICAL_INTERPRETATION = "ANALYTICAL_INTERPRETATION"
    DATA_QUALITY_WARNING = "DATA_QUALITY_WARNING"


# Logical domain groups covering the NFPC baseline feature set without overlap.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "network_counterparty": (
        "distinct_cp_cnt",
        "distinct_credit_cp_cnt",
        "distinct_debit_cp_cnt",
        "repeat_cp_tx_share",
        "top1_cp_share",
        "cp_hhi",
        "bidirectional_cp_cnt",
        "avg_cp_acct_degree",
        "max_cp_acct_degree",
        "shared_cp_cnt",
        "shared_cp_share",
        "two_hop_peer_acct_cnt",
    ),
    "velocity_burst_dormancy": (
        "max_tx_1d",
        "max_tx_7d",
        "max_tx_30d",
        "max_tx_90d",
        "max_1d_to_mean_daily_ratio",
        "max_7d_to_30d_ratio",
        "max_credit_1d_inr",
        "max_debit_1d_inr",
        "same_ts_tie_cnt",
        "rapid_pass_through_cnt",
        "rapid_pass_through_share",
        "max_gap_days",
        "mean_gap_days",
        "p95_gap_days",
        "gaps_gt_30d_cnt",
        "gaps_gt_90d_cnt",
        "post_dormancy_30d_max_tx_7d",
        "post_dormancy_90d_max_tx_7d",
    ),
    "amounts_structuring": (
        "amt_mean_inr",
        "amt_std_inr",
        "amt_cv",
        "amt_median_inr",
        "amt_iqr_inr",
        "amt_p95_inr",
        "amt_max_inr",
        "amt_min_inr",
        "amt_log_median",
        "round_1k_share",
        "round_5k_share",
        "round_10k_share",
        "near_50k_structuring_share",
    ),
    "cashflow_reversals": (
        "has_tx",
        "tx_cnt",
        "debit_cnt",
        "credit_cnt",
        "debit_credit_cnt_ratio",
        "active_days",
        "span_days",
        "tx_per_active_day",
        "tx_per_span_day",
        "gross_credit_inr",
        "gross_debit_inr",
        "net_credit_inr",
        "net_debit_inr",
        "net_cashflow_inr",
        "flow_balance_ratio",
        "credit_to_debit_amt_ratio",
        "reversal_cnt",
        "reversal_credit_cnt",
        "reversal_debit_cnt",
        "reversal_share",
        "reversal_abs_amt_inr",
    ),
    "channels_timing": (
        "night_tx_share",
        "weekend_tx_share",
        "month_end_boundary_share",
        "distinct_channels",
        "distinct_mccs",
        "upi_tx_share",
        "top_channel_share",
        "channel_entropy",
    ),
    "customer_kyc_profile": (
        "customer_age_years",
        "rel_tenure_years",
        "pin_mismatch_flag",
        "branch_cust_pin_mismatch",
        "customer_acct_cnt",
        "loan_count",
        "cc_count",
        "od_count",
        "ka_count",
        "sa_count",
        "loan_sum",
        "cc_sum",
        "od_sum",
        "ka_sum",
        "sa_sum",
        "kyc_compliant",
        "kyc_before_open_flag",
        "pan_available",
        "aadhaar_available",
        "passport_available",
        "mobile_banking_flag",
        "internet_banking_flag",
        "atm_card_flag",
        "demat_flag",
        "credit_card_flag",
        "fastag_flag",
    ),
    "static_account_balances": (
        "account_age_at_cutoff_days",
        "tx_before_open_flag",
        "product_code",
        "product_family",
        "num_chequebooks",
        "nomination_flag",
        "cheque_allowed",
        "cheque_availed",
        "rural_branch",
        "branch_pin_missing",
        "avg_bal_missing",
        "avg_balance",
        "monthly_avg_balance",
        "quarterly_avg_balance",
        "daily_avg_balance",
        "has_neg_balance",
    ),
}

_GROUP_LABELS: dict[str, str] = {
    "network_counterparty": "Network & Counterparty Structure",
    "velocity_burst_dormancy": "Velocity, Bursts & Dormancy",
    "amounts_structuring": "Amount Distribution & Structuring Bands",
    "cashflow_reversals": "Cashflow Volume & Reversals",
    "channels_timing": "Channels, MCCs & Timing",
    "customer_kyc_profile": "Customer Relationship & KYC Profile",
    "static_account_balances": "Static Account Metadata & Balances",
}

_LEAKY_COLUMNS = frozenset({
    "is_mule",
    "mule_flag_date",
    "alert_reason",
    "flagged_by_branch",
    "freeze_date",
    "unfreeze_date",
    "account_status",
})


def _canonicalize_for_hash(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6) if np.isfinite(value) else str(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _canonicalize_for_hash(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_hash(v) for v in value]
    return value


def _make_evidence_id(
    subject_id: str,
    evidence_type: EvidenceType,
    method: str,
    payload: dict[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "subject_id": str(subject_id),
            "evidence_type": str(evidence_type),
            "method": str(method),
            "payload": _canonicalize_for_hash(payload),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"EV_{digest}"


def _build_item(
    *,
    subject_id: str,
    evidence_type: EvidenceType,
    title: str,
    description: str,
    method: str,
    metric_value: Any,
    data_source: str,
    limitation: str,
    source_tx_ids: list[str] | None = None,
    time_range: str | None = None,
    reproducibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tx_ids = sorted({str(t) for t in (source_tx_ids or [])})
    repro = dict(reproducibility or {})
    payload = {
        "title": title,
        "metric_value": metric_value,
        "source_tx_ids": tx_ids,
        "time_range": time_range,
        "data_source": data_source,
    }
    return {
        "evidence_id": _make_evidence_id(subject_id, evidence_type, method, payload),
        "subject_id": str(subject_id),
        "evidence_type": evidence_type.value,
        "title": title,
        "description": description,
        "source_tx_ids": tx_ids,
        "time_range": time_range,
        "method": method,
        "metric_value": _canonicalize_for_hash(metric_value),
        "data_source": data_source,
        "limitation": limitation,
        "reproducibility": repro,
    }


def compute_grouped_occlusion_attribution(
    bundle: dict[str, Any],
    account_row: dict[str, Any],
    reference_values: dict[str, Any],
    feature_groups: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Compute exact grouped feature-occlusion attribution on a frozen model bundle.

    Replaces each logical feature group simultaneously with reference values
    (e.g., training-population medians / modes) and measures
    `score_delta = base_score - occluded_score` in one batched `predict_proba` call.

    - Positive `score_delta`: this account's features in the group pushed the
      uncalibrated score *upward* relative to the reference baseline.
    - Negative `score_delta`: this account's features in the group pushed the
      uncalibrated score *downward* relative to the reference baseline.
    """
    ordered_cols: list[str] = list(bundle["ordered_cols"])
    leaky_present = set(ordered_cols) & _LEAKY_COLUMNS
    if leaky_present:
        raise ValueError(f"Refusing to attribute model containing leaky cols: {leaky_present}")

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    groups = feature_groups or FEATURE_GROUPS

    base_row = {col: account_row.get(col) for col in ordered_cols}
    batch_rows = [base_row]
    group_meta: list[tuple[str, list[str]]] = []

    col_set = set(ordered_cols)
    for gname, gcols in groups.items():
        active = [c for c in gcols if c in col_set]
        if not active:
            continue
        perturbed = dict(base_row)
        for c in active:
            if c in reference_values:
                perturbed[c] = reference_values[c]
            else:
                perturbed[c] = np.nan
        batch_rows.append(perturbed)
        group_meta.append((gname, active))

    batch_df = pd.DataFrame(batch_rows, columns=ordered_cols)
    # Match exact numeric/categorical dtypes expected by sklearn ColumnTransformer.
    cat_cols = set(bundle.get("categorical_cols", ()))
    for col in ordered_cols:
        if col in cat_cols:
            batch_df[col] = batch_df[col].fillna("MISSING").astype(str)
        else:
            batch_df[col] = pd.to_numeric(batch_df[col], errors="coerce")

    X = preprocessor.transform(batch_df)
    probs = model.predict_proba(X)[:, 1]
    base_score = float(probs[0])

    attributions: list[dict[str, Any]] = []
    for idx, (gname, active_cols) in enumerate(group_meta, start=1):
        occ_score = float(probs[idx])
        delta = base_score - occ_score
        attributions.append({
            "group": gname,
            "label": _GROUP_LABELS.get(gname, gname),
            "n_features_perturbed": len(active_cols),
            "occluded_score": round(occ_score, 6),
            "score_delta": round(delta, 6),
            "direction": (
                "upward" if delta > 1e-6 else ("downward" if delta < -1e-6 else "neutral")
            ),
        })

    attributions.sort(key=lambda r: (-abs(r["score_delta"]), r["group"]))
    return {
        "model_id": str(bundle.get("model_id", "unknown")),
        "model_version": str(bundle.get("model_version", "unknown")),
        "base_score": round(base_score, 6),
        "score_label": "MODEL SCORE (UNCALIBRATED)",
        "method": "grouped_feature_occlusion_vs_reference_median_mode",
        "groups": attributions,
        "disclaimer": (
            "Grouped occlusion measures sensitivity of the uncalibrated model output "
            "to replacing correlated feature groups with reference baselines; it does "
            "not imply causal responsibility or independent additive contributions."
        ),
    }


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def build_account_explanation_v2(
    account_id: str,
    *,
    feature_row: dict[str, Any] | None = None,
    flow_row: dict[str, Any] | None = None,
    pattern_row: dict[str, Any] | None = None,
    peer_row: dict[str, Any] | None = None,
    flow_events: list[dict[str, Any]] | None = None,
    model_score: float | None = None,
    prediction_source: str | None = None,
    model_id: str | None = None,
    occlusion: dict[str, Any] | None = None,
    cutoff_ts: str | None = None,
) -> dict[str, Any]:
    """Assemble a provenance-tagged, investigator-readable account dossier."""
    aid = str(account_id)
    feat = feature_row or {}
    flow = flow_row or {}
    pat = pattern_row or {}
    peer = peer_row or {}
    events = flow_events or []
    repro_base = {"cutoff_ts": cutoff_ts, "model_id": model_id}

    items: list[dict[str, Any]] = []

    # 1. Observed facts — ledger activity & dates
    tx_cnt = int(flow.get("total_tx_cnt") or feat.get("tx_cnt") or 0)
    rev_cnt = int(flow.get("reversal_cnt") or feat.get("reversal_cnt") or 0)
    cp_cnt = int(flow.get("distinct_cp_cnt") or feat.get("distinct_cp_cnt") or 0)
    currency = str(flow.get("currency") or "INR")
    first_ts = flow.get("first_tx_ts")
    last_ts = flow.get("last_tx_ts")
    t_range = (
        f"{first_ts} to {last_ts}"
        if first_ts is not None and last_ts is not None
        else None
    )

    items.append(
        _build_item(
            subject_id=aid,
            evidence_type=EvidenceType.OBSERVED_FACT,
            title="Account ledger activity summary",
            description=(
                f"Observed {tx_cnt:,} ledger row(s) across {cp_cnt:,} distinct "
                f"counterparties in {currency} ({rev_cnt:,} reversal row(s))."
            ),
            method="duckdb_ledger_aggregation",
            metric_value={
                "total_tx_cnt": tx_cnt,
                "distinct_cp_cnt": cp_cnt,
                "reversal_cnt": rev_cnt,
                "currency": currency,
            },
            data_source="transactions.parquet",
            limitation="Single-entry ledger reflects recorded entries within dataset window.",
            time_range=t_range,
            reproducibility=repro_base,
        )
    )

    if tx_cnt == 0:
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.DATA_QUALITY_WARNING,
                title="Zero transaction history",
                description=(
                    "Account has zero recorded transactions in the NFPC dataset window. "
                    "Flow, pattern, and behavioural peer indicators are unavailable."
                ),
                method="has_tx_check",
                metric_value={"has_tx": 0},
                data_source="transactions.parquet",
                limitation="Model output relies strictly on static account/customer metadata.",
                reproducibility=repro_base,
            )
        )

    if rev_cnt > 0:
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.DATA_QUALITY_WARNING,
                title="Negative reversal transactions present",
                description=(
                    f"Account contains {rev_cnt:,} reversal row(s). Reversals are excluded "
                    "from gross inflow/outflow and pass-through denominators."
                ),
                method="reversal_flag_check",
                metric_value={"reversal_cnt": rev_cnt},
                data_source="transactions.parquet",
                limitation="Reversals may reflect disputes, errors, or operational corrections.",
                time_range=t_range,
                reproducibility=repro_base,
            )
        )

    if int(feat.get("kyc_before_open_flag") or 0) == 1:
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.DATA_QUALITY_WARNING,
                title="KYC date precedes account opening date",
                description=(
                    "Source metadata records a KYC timestamp earlier than account_opening_date. "
                    "Common in legacy migrations or relationship-level KYC reuse."
                ),
                method="metadata_chronology_check",
                metric_value={"kyc_before_open_flag": 1},
                data_source="accounts.csv + customers.csv",
                limitation="Data quirk — not evidence of misconduct.",
                reproducibility=repro_base,
            )
        )

    if int(feat.get("tx_before_open_flag") or 0) == 1:
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.DATA_QUALITY_WARNING,
                title="Transaction precedes recorded account opening date",
                description=(
                    "One or more ledger rows pre-date account_opening_date. "
                    "New-account ramp metrics safely exclude pre-opening rows."
                ),
                method="opening_date_chronology_check",
                metric_value={"tx_before_open_flag": 1},
                data_source="transactions.parquet + accounts.csv",
                limitation="Possible backdated migration or source date mismatch.",
                reproducibility=repro_base,
            )
        )

    # 2. Computed indicators — flow, pass-through, dormancy, structuring, LOAO peer
    pt_ratio = _safe_float(flow.get("pass_through_ratio_window"))
    hold_med = _safe_float(flow.get("holding_time_median_min"))
    matched_amt = _safe_float(flow.get("matched_flow_proxy_amt"))
    if tx_cnt > 0 and pt_ratio is not None:
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.COMPUTED_INDICATOR,
                title="Pass-through proximity indicator",
                description=(
                    f"Within the lookback window, matched proximity flow is "
                    f"{currency} {matched_amt:,.2f} (ratio {pt_ratio:.3f}, "
                    f"median holding gap {hold_med if hold_med is not None else 'n/a'} min)."
                ),
                method="strict_prior_credit_window_proxy",
                metric_value={
                    "pass_through_ratio_window": pt_ratio,
                    "matched_flow_proxy_amt": matched_amt,
                    "holding_time_median_min": hold_med,
                    "pt_1h_event_cnt": int(flow.get("pt_1h_event_cnt") or 0),
                },
                data_source="nfpc_flow",
                limitation=(
                    "Temporal/amount proximity pairing only; does NOT prove direct "
                    "transaction-level tracing of identical funds."
                ),
                source_tx_ids=[
                    tid
                    for ev in events
                    for tid in (ev.get("credit_tx_id"), ev.get("debit_tx_id"))
                    if tid
                ][:20],
                time_range=t_range,
                reproducibility=repro_base,
            )
        )

    if pat:
        r90 = int(pat.get("reactivation_count_90d") or 0)
        p2m = _safe_float(pat.get("peak_to_median_monthly_ratio"))
        b45 = _safe_float(pat.get("band_45k_50k_share"))
        rep_s = _safe_float(pat.get("exact_repeat_amt_share"))
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.COMPUTED_INDICATOR,
                title="Dormancy, ramp and amount-band indicators",
                description=(
                    f"90-day reactivations: {r90}; peak/median monthly ratio: "
                    f"{p2m if p2m is not None else 0.0:.2f}; 45k-50k band share: "
                    f"{(b45 or 0.0) * 100:.1f}%; exact-repeat amount share: "
                    f"{(rep_s or 0.0) * 100:.1f}%."
                ),
                method="nfpc_pattern_aggregation",
                metric_value={
                    "reactivation_count_90d": r90,
                    "peak_to_median_monthly_ratio": p2m,
                    "band_45k_50k_share": b45,
                    "exact_repeat_amt_share": rep_s,
                    "first_30d_tx_share": _safe_float(pat.get("first_30d_tx_share")),
                    "same_day_same_cp_multi_debit_cnt": int(
                        pat.get("same_day_same_cp_multi_debit_cnt") or 0
                    ),
                },
                data_source="nfpc_patterns",
                limitation=(
                    "Near-threshold bands and reactivations occur routinely in legitimate "
                    "salary, business, and seasonal accounts."
                ),
                time_range=t_range,
                reproducibility=repro_base,
            )
        )

    if peer:
        z_summary = {
            k: _safe_float(v)
            for k, v in peer.items()
            if k.endswith("_z") and _safe_float(v) is not None
        }
        if z_summary:
            top_metric, top_z = max(z_summary.items(), key=lambda kv: abs(kv[1] or 0.0))
            items.append(
                _build_item(
                    subject_id=aid,
                    evidence_type=EvidenceType.COMPUTED_INDICATOR,
                    title="LOAO peer-cohort deviation",
                    description=(
                        f"Strongest leave-one-account-out deviation is {top_metric} = "
                        f"{top_z:+.2f} MAD units (branch fallback level: "
                        f"{peer.get('branch_peer_level', 'none')})."
                    ),
                    method="loao_robust_median_mad_z",
                    metric_value={**z_summary, "top_metric": top_metric},
                    data_source="nfpc_patterns.compute_account_loao_peers",
                    limitation=(
                        "Peer cohorts reflect available metadata only; merchant/business "
                        "activity is not explicitly labelled in NFPC."
                    ),
                    reproducibility=repro_base,
                )
            )

    # 3. Model output (strictly labeled uncalibrated + separated source)
    if model_score is not None:
        src = str(prediction_source or "unknown")
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.MODEL_OUTPUT,
                title="MODEL SCORE (UNCALIBRATED)",
                description=(
                    f"Model {model_id or 'unknown'} produced an uncalibrated ranking score "
                    f"of {float(model_score):.4f} (prediction_source={src})."
                ),
                method="frozen_model_inference",
                metric_value={
                    "model_score": float(model_score),
                    "prediction_source": src,
                    "model_id": model_id,
                    "score_label": "MODEL SCORE (UNCALIBRATED)",
                },
                data_source=f"model:{model_id or 'unknown'}",
                limitation=(
                    "Uncalibrated ranking output from a class-weighted classifier, NOT a "
                    "probability of fraud or proof of criminal activity. Never mix cv_oof "
                    "and frozen_baseline_v1 scores."
                ),
                reproducibility=repro_base,
            )
        )
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.DATA_QUALITY_WARNING,
                title="Score calibration disclaimer",
                description=(
                    "Displayed score is UNCALIBRATED and intended strictly for human "
                    "investigation prioritisation."
                ),
                method="calibration_status_notice",
                metric_value={"calibration_status": "uncalibrated"},
                data_source="model_manifest",
                limitation="Do not apply automatic account freezes based solely on this score.",
                reproducibility=repro_base,
            )
        )

    if occlusion and occlusion.get("groups"):
        top_grp = occlusion["groups"][0]
        items.append(
            _build_item(
                subject_id=aid,
                evidence_type=EvidenceType.MODEL_OUTPUT,
                title="Grouped feature-occlusion sensitivity",
                description=(
                    f"Largest model-output shift came from '{top_grp['label']}' "
                    f"(delta {top_grp['score_delta']:+.4f} when replaced with reference "
                    f"median/mode)."
                ),
                method=occlusion["method"],
                metric_value={
                    "base_score": occlusion["base_score"],
                    "groups": occlusion["groups"],
                },
                data_source=f"model:{occlusion.get('model_id', 'unknown')}",
                limitation=occlusion["disclaimer"],
                reproducibility=repro_base,
            )
        )

    # 4. Cautious analytical interpretation
    highlights: list[str] = []
    if pt_ratio is not None and pt_ratio >= 0.70 and (hold_med or 1e9) <= 120.0:
        highlights.append("high short-gap pass-through proximity")
    if pat and int(pat.get("reactivation_count_90d") or 0) > 0:
        highlights.append("activity following >=90d dormancy")
    if pat and (_safe_float(pat.get("band_45k_50k_share")) or 0.0) >= 0.25:
        highlights.append("elevated 45k-50k INR amount-band share")
    if highlights:
        interp_text = (
            "Review indicators present: "
            + ", ".join(highlights)
            + ". Alternative benign explanations (salary cycles, property/vendor "
            "payments, savings reallocation, festive spending) must be verified "
            "by an investigator."
        )
    else:
        interp_text = (
            "No extreme heuristic flow/pattern indicators triggered above review "
            "thresholds; interpret model ranking alongside transaction history and "
            "counterparty context."
        )

    items.append(
        _build_item(
            subject_id=aid,
            evidence_type=EvidenceType.ANALYTICAL_INTERPRETATION,
            title="Investigative triage synthesis",
            description=interp_text,
            method="rule_based_cautious_synthesis_v2",
            metric_value={"triggered_highlights": highlights},
            data_source="phase5a_intelligence_engine",
            limitation="Analytical interpretation only — requires human review.",
            reproducibility=repro_base,
        )
    )

    return {
        "account_id": aid,
        "schema_version": "explain_v2.0",
        "evidence_count": len(items),
        "evidence_by_type": {
            et.value: sum(1 for it in items if it["evidence_type"] == et.value)
            for et in EvidenceType
        },
        "items": items,
        "traceable_flow_events": events,
    }


def build_network_explanation_v2(
    cluster_row: dict[str, Any],
    *,
    shared_cp_sample: list[str] | None = None,
    cutoff_ts: str | None = None,
) -> dict[str, Any]:
    """Assemble a provenance-tagged dossier for one candidate shared-CP cluster."""
    cid = str(cluster_row["component_id"])
    n_acct = int(cluster_row["account_count"])
    n_cp = int(cluster_row["counterparty_count"])
    n_edge = int(cluster_row["edge_count"])
    repro = {"cutoff_ts": cutoff_ts}

    items: list[dict[str, Any]] = [
        _build_item(
            subject_id=cid,
            evidence_type=EvidenceType.OBSERVED_FACT,
            title="Candidate cluster bipartite topology",
            description=(
                f"Component links {n_acct:,} ACCT_* account(s) via {n_cp:,} shared "
                f"CP_* counterpart(ies) across {n_edge:,} backbone edge(s)."
            ),
            method="shared_cp_connected_component",
            metric_value={
                "account_count": n_acct,
                "counterparty_count": n_cp,
                "edge_count": n_edge,
                "density": _safe_float(cluster_row.get("density")),
                "shared_cp_sample": sorted(str(c) for c in (shared_cp_sample or [])[:15]),
            },
            data_source="nfpc_network",
            limitation=(
                "ACCT_* and CP_* nodes are strictly distinct; shared counterparties "
                "alone may represent legitimate merchants, payroll, or family ties."
            ),
            reproducibility=repro,
        ),
        _build_item(
            subject_id=cid,
            evidence_type=EvidenceType.COMPUTED_INDICATOR,
            title="Decomposed cluster priority metrics",
            description=(
                f"Priority {float(cluster_row['cluster_priority_score']):.4f} = "
                f"raw topology {float(cluster_row['raw_topology_score']):.4f} × "
                f"size shrinkage {float(cluster_row['size_shrinkage']):.4f} "
                f"(shared_cp={float(cluster_row['shared_cp_strength']):.3f}, "
                f"sync_24h={float(cluster_row['temporal_sync']):.3f}, "
                f"same_branch={float(cluster_row['branch_concentration']):.3f})."
            ),
            method="decomposed_cluster_priority_v1",
            metric_value={
                "cluster_priority_score": _safe_float(cluster_row.get("cluster_priority_score")),
                "raw_topology_score": _safe_float(cluster_row.get("raw_topology_score")),
                "size_shrinkage": _safe_float(cluster_row.get("size_shrinkage")),
                "shared_cp_strength": _safe_float(cluster_row.get("shared_cp_strength")),
                "temporal_sync": _safe_float(cluster_row.get("temporal_sync")),
                "branch_concentration": _safe_float(cluster_row.get("branch_concentration")),
            },
            data_source="nfpc_cluster_risk",
            limitation="Investigation-triage ranking only, NOT a probability of guilt.",
            reproducibility=repro,
        ),
        _build_item(
            subject_id=cid,
            evidence_type=EvidenceType.MODEL_OUTPUT,
            title="Split-separated member model scores",
            description=(
                f"Coverage: {cluster_row.get('split_coverage', 'none')}. "
                f"cv_oof (n={int(cluster_row.get('oof_member_cnt') or 0)}): "
                f"mean={cluster_row.get('oof_mean_score')}; "
                f"frozen_baseline_v1 (n={int(cluster_row.get('frozen_member_cnt') or 0)}): "
                f"mean={cluster_row.get('frozen_mean_score')}."
            ),
            method="split_separated_member_score_summary",
            metric_value={
                "split_coverage": cluster_row.get("split_coverage"),
                "oof_member_cnt": int(cluster_row.get("oof_member_cnt") or 0),
                "oof_mean_score": _safe_float(cluster_row.get("oof_mean_score")),
                "frozen_member_cnt": int(cluster_row.get("frozen_member_cnt") or 0),
                "frozen_mean_score": _safe_float(cluster_row.get("frozen_mean_score")),
            },
            data_source="detection_run_parquet",
            limitation=(
                "Uncalibrated scores; cv_oof (train reference) and frozen_baseline_v1 "
                "(unlabelled test) are intentionally never averaged together."
            ),
            reproducibility=repro,
        ),
        _build_item(
            subject_id=cid,
            evidence_type=EvidenceType.ANALYTICAL_INTERPRETATION,
            title="Candidate-cluster review guidance",
            description=(
                "Unsupervised shared-counterparty cluster flagged for analyst review. "
                "Verify shared counterparty identity, branch relationship, and transaction "
                "timing before concluding coordination."
            ),
            method="network_triage_interpretation_v2",
            metric_value={"candidate_only": True},
            data_source="phase5a_intelligence_engine",
            limitation="Not a confirmed criminal network or mule ring.",
            reproducibility=repro,
        ),
    ]

    return {
        "component_id": cid,
        "schema_version": "explain_v2.0",
        "evidence_count": len(items),
        "evidence_by_type": {
            et.value: sum(1 for it in items if it["evidence_type"] == et.value)
            for et in EvidenceType
        },
        "items": items,
    }
