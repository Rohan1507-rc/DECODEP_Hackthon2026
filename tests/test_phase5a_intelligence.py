"""Comprehensive tests for Phase 5A Intelligence Engine.

Covers:
- `src/aml/nfpc_flow.py`: rapid pass-through, holding time, same-timestamp
  exclusion, rolling windows (1h/24h/7d/extra), `cutoff_ts` future-leakage
  prevention, reversal separation, currency safety, single-timestamp cp_hhi_shift,
  zero-tx preservation, and traceable proximity evidence events.
- `src/aml/nfpc_patterns.py`: dormancy/reactivation, monthly burst shift,
  new-account ramp (incl. tx-before-open safety), structuring bands, exact
  repeats, same-day splitting proxy, LOAO peer self-exclusion, `fit_account_ids`
  isolation, and branch fallback.
- `src/aml/nfpc_cluster_risk.py`: temporal co-activity (`1h`/`24h`/`7d`),
  `ACCT_*`/`CP_*` provenance, size shrinkage vs edge strength, strict `cv_oof`
  vs `frozen_baseline_v1` separation, and missing optional inputs.
- `backend/explain_v2.py`: 5-value `EvidenceType` taxonomy, deterministic
  SHA-256 `evidence_id`, zero fabricated tx IDs, grouped feature-occlusion
  attribution on a real sklearn pipeline, and network explanation separation.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from aml.nfpc_cluster_risk import (
    build_shared_cp_backbone,
    compute_temporal_coactivity,
    find_connected_components,
    score_clusters,
)
from aml.nfpc_flow import build_flow_features, extract_flow_evidence_events
from aml.nfpc_patterns import build_pattern_features, compute_account_loao_peers
from backend.explain_v2 import (
    EvidenceType,
    build_account_explanation_v2,
    build_network_explanation_v2,
    compute_grouped_occlusion_attribution,
)


def _make_con(
    tx_rows: list[dict], acct_rows: list[dict] | None = None
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "transaction_id",
            "account_id",
            "counterparty_id",
            "transaction_timestamp",
            "txn_type",
            "amount",
            "currency",
            "is_reversal",
        ],
    )
    tx_df["transaction_timestamp"] = pd.to_datetime(tx_df["transaction_timestamp"])
    tx_df["amount"] = tx_df["amount"].astype(float)
    tx_df["abs_amount"] = tx_df["amount"].abs()
    tx_df["signed_amount"] = np.where(
        tx_df["txn_type"] == "C", tx_df["amount"], -tx_df["amount"]
    )
    tx_df["is_reversal"] = tx_df["is_reversal"].astype(bool)
    con.register("_tx_df", tx_df)
    con.execute("CREATE TABLE transactions AS SELECT * FROM _tx_df")
    con.unregister("_tx_df")

    if acct_rows is not None:
        adf = pd.DataFrame(
            acct_rows,
            columns=[
                "account_id",
                "account_opening_date",
                "branch_code",
                "product_family",
                "rural_branch",
            ],
        )
        adf["account_opening_date"] = pd.to_datetime(adf["account_opening_date"]).dt.date
        con.register("_acct_df", adf)
        con.execute("CREATE TABLE accounts_safe AS SELECT * FROM _acct_df")
        con.unregister("_acct_df")
    return con


def _tx(
    tid: str,
    aid: str,
    cp: str,
    ts: str,
    ttype: str,
    amt: float,
    currency: str = "INR",
    is_rev: bool = False,
) -> dict:
    return {
        "transaction_id": tid,
        "account_id": aid,
        "counterparty_id": cp,
        "transaction_timestamp": ts,
        "txn_type": ttype,
        "amount": amt,
        "currency": currency,
        "is_reversal": is_rev,
    }


def _acct(
    aid: str,
    open_dt: str | None = "2023-01-01",
    branch: int = 101,
    pfam: str = "SAVINGS",
    rural: str = "N",
) -> dict:
    return {
        "account_id": aid,
        "account_opening_date": open_dt,
        "branch_code": branch,
        "product_family": pfam,
        "rural_branch": rural,
    }


def test_flow_pass_through_holding_time_and_same_ts_exclusion() -> None:
    txs = [
        # Credit at 10:00, Debit at 10:30 (30 min hold, matched=1000)
        _tx("T1", "ACCT_1", "CP_A", "2024-01-01 10:00:00", "C", 1000.0),
        _tx("T2", "ACCT_1", "CP_B", "2024-01-01 10:30:00", "D", 1000.0),
        # Same-timestamp pair on ACCT_2: credit MUST NOT match same-ts debit.
        _tx("T3", "ACCT_2", "CP_A", "2024-01-01 10:00:00", "C", 500.0),
        _tx("T4", "ACCT_2", "CP_B", "2024-01-01 10:00:00", "D", 500.0),
        # Single-tx ACCT_3 (tests cp_hhi_shift == 0.0)
        _tx("T5", "ACCT_3", "CP_C", "2024-01-01 12:00:00", "C", 250.0),
    ]
    accts = [_acct("ACCT_1"), _acct("ACCT_2"), _acct("ACCT_3"), _acct("ACCT_0")]
    con = _make_con(txs, accts)

    df = build_flow_features(
        con,
        match_window_hours=24,
        extra_window_hours=6,
        accounts_view="accounts_safe",
    ).set_index("account_id")

    assert int(df.loc["ACCT_0", "has_tx"]) == 0
    assert int(df.loc["ACCT_0", "total_tx_cnt"]) == 0

    assert df.loc["ACCT_1", "matched_flow_proxy_amt"] == pytest.approx(1000.0)
    assert df.loc["ACCT_1", "pass_through_ratio_window"] == pytest.approx(1.0)
    assert df.loc["ACCT_1", "holding_time_median_min"] == pytest.approx(30.0)
    assert int(df.loc["ACCT_1", "pt_1h_event_cnt"]) == 1
    assert int(df.loc["ACCT_1", "max_tx_extra_window"]) == 2

    # Same-timestamp excluded
    assert df.loc["ACCT_2", "matched_flow_proxy_amt"] == pytest.approx(0.0)
    assert int(df.loc["ACCT_2", "pt_window_event_cnt"]) == 0
    assert df.loc["ACCT_2", "cp_hhi_shift"] == pytest.approx(0.0)

    # Single-timestamp account has 0.0 cp_hhi_shift (not negative)
    assert df.loc["ACCT_3", "cp_hhi_shift"] == pytest.approx(0.0)

    # Evidence event extraction matches exact IDs & disclaimer
    evs = extract_flow_evidence_events(con, "ACCT_1", match_window_hours=24, limit=5)
    assert len(evs) == 1
    assert evs[0]["credit_tx_id"] == "T1"
    assert evs[0]["debit_tx_id"] == "T2"
    assert evs[0]["holding_time_min"] == pytest.approx(30.0)
    assert "does not prove direct" in evs[0]["disclaimer"]
    assert extract_flow_evidence_events(con, "ACCT_2", match_window_hours=24) == []


def test_flow_reversals_currency_isolation_and_cutoff_causality() -> None:
    txs = [
        _tx("T1", "ACCT_1", "CP_A", "2024-01-01 10:00:00", "C", 5000.0, "INR", False),
        _tx("T2", "ACCT_1", "CP_A", "2024-01-01 10:05:00", "C", -5000.0, "INR", True),
        _tx("T3", "ACCT_1", "CP_B", "2024-01-01 10:10:00", "D", 4000.0, "USD", False),
        # Future row beyond cutoff
        _tx("T4", "ACCT_1", "CP_C", "2024-02-01 10:00:00", "D", 3000.0, "INR", False),
    ]
    con = _make_con(txs)
    df = build_flow_features(con, cutoff_ts="2024-01-15 00:00:00")
    assert set(df["currency"]) == {"INR", "USD"}
    inr = df[df["currency"] == "INR"].iloc[0]
    usd = df[df["currency"] == "USD"].iloc[0]
    assert inr["gross_inflow_amt"] == pytest.approx(5000.0)
    assert inr["gross_outflow_amt"] == pytest.approx(0.0)  # future T4 excluded
    assert int(inr["reversal_cnt"]) == 1
    assert inr["reversal_credit_abs_amt"] == pytest.approx(5000.0)
    # USD debit MUST NOT match INR credit
    assert usd["matched_flow_proxy_amt"] == pytest.approx(0.0)
    assert usd["gross_outflow_amt"] == pytest.approx(4000.0)

    # Blank currency raises ValueError
    bad_con = _make_con([_tx("T9", "ACCT_9", "CP_Z", "2024-01-01 10:00:00", "C", 10.0, "   ")])
    with pytest.raises(ValueError, match="missing/blank currency"):
        build_flow_features(bad_con)


def test_pattern_features_dormancy_ramp_structuring_and_splitting() -> None:
    txs = [
        # Pre-opening transaction: must NOT produce negative days_open_to_first_tx
        _tx("T0", "ACCT_PRE", "CP_1", "2023-12-20 09:00:00", "C", 100.0),
        # ACCT_1: opens 2024-01-01, active on day 2, dormant >90d, bursts in May
        _tx("T1", "ACCT_1", "CP_1", "2024-01-03 10:00:00", "C", 49_000.0),
        _tx("T2", "ACCT_1", "CP_2", "2024-01-04 10:00:00", "D", 49_000.0),
        _tx("T3", "ACCT_1", "CP_2", "2024-01-04 11:00:00", "D", 49_000.0),
        # 120+ days later -> 90d reactivation
        _tx("T4", "ACCT_1", "CP_3", "2024-05-10 10:00:00", "C", 10_000.0),
        _tx("T5", "ACCT_1", "CP_3", "2024-05-10 11:00:00", "C", 10_000.0),
        _tx("T6", "ACCT_1", "CP_3", "2024-05-10 12:00:00", "C", 10_000.0),
        _tx("T7", "ACCT_1", "CP_4", "2024-05-11 10:00:00", "D", 10_000.0),
        # Reversal must not inflate structuring band share
        _tx("T8", "ACCT_1", "CP_4", "2024-05-11 10:05:00", "D", -49_000.0, is_rev=True),
    ]
    accts = [
        _acct("ACCT_1", open_dt="2024-01-01"),
        _acct("ACCT_PRE", open_dt="2024-01-01"),
        _acct("ACCT_ZERO", open_dt="2024-01-01"),
    ]
    con = _make_con(txs, accts)
    pat = build_pattern_features(con).set_index("account_id")

    assert pd.isna(pat.loc["ACCT_PRE", "days_open_to_first_tx"])
    assert int(pat.loc["ACCT_ZERO", "tx_cnt"]) == 0
    assert pat.loc["ACCT_ZERO", "band_45k_50k_share"] == pytest.approx(0.0)

    r1 = pat.loc["ACCT_1"]
    assert int(r1["reactivation_count_90d"]) == 1
    assert int(r1["reactivation_count_30d"]) == 1
    assert r1["days_open_to_first_tx"] == pytest.approx(2.0)
    assert int(r1["first_30d_tx_cnt"]) == 3
    assert int(r1["band_45k_50k_cnt"]) == 3
    assert r1["band_45k_50k_share"] == pytest.approx(3.0 / 7.0)  # reversal excluded
    assert int(r1["same_day_same_cp_multi_debit_cnt"]) == 1  # T2 & T3
    assert r1["exact_repeat_amt_share"] == pytest.approx(1.0)  # 3x49k + 4x10k all >=3x

    # Cutoff causality
    pat_cut = build_pattern_features(con, cutoff_ts="2024-02-01 00:00:00").set_index("account_id")
    assert int(pat_cut.loc["ACCT_1", "reactivation_count_90d"]) == 0
    assert int(pat_cut.loc["ACCT_1", "tx_cnt"]) == 3


def test_loao_peer_self_exclusion_and_train_only_fit() -> None:
    rows = []
    # 12 train accounts in branch 10: 11 normal + 1 extreme outlier
    for i in range(11):
        rows.append({
            "account_id": f"TR_{i:02d}",
            "currency": "INR",
            "product_family": "SAVINGS",
            "rural_branch": "N",
            "branch_code": 10,
            "tx_cnt": 10 + i % 3,
            "distinct_cp_cnt": 5,
            "gross_inflow_amt": 5000.0,
            "pass_through_ratio_window": 0.2,
            "band_45k_50k_share": 0.0,
            "first_30d_tx_share": 0.1,
        })
    rows.append({
        "account_id": "TR_OUTLIER",
        "currency": "INR",
        "product_family": "SAVINGS",
        "rural_branch": "N",
        "branch_code": 10,
        "tx_cnt": 5000,
        "distinct_cp_cnt": 800,
        "gross_inflow_amt": 5_000_000.0,
        "pass_through_ratio_window": 0.99,
        "band_45k_50k_share": 0.8,
        "first_30d_tx_share": 0.9,
    })
    # Test account with extreme value MUST NOT contaminate train peer stats.
    rows.append({
        "account_id": "TE_01",
        "currency": "INR",
        "product_family": "SAVINGS",
        "rural_branch": "N",
        "branch_code": 10,
        "tx_cnt": 999999,
        "distinct_cp_cnt": 99999,
        "gross_inflow_amt": 9e9,
        "pass_through_ratio_window": 1.0,
        "band_45k_50k_share": 1.0,
        "first_30d_tx_share": 1.0,
    })
    df = pd.DataFrame(rows)
    fit_ids = {f"TR_{i:02d}" for i in range(11)} | {"TR_OUTLIER"}

    res = compute_account_loao_peers(
        df, fit_account_ids=fit_ids, min_peer_size=10, branch_min_peer_size=10
    ).set_index("account_id")

    assert res.loc["TR_OUTLIER", "branch_peer_level"] == "currency+branch_code"
    assert res.loc["TR_OUTLIER", "tx_cnt_branch_z"] == pytest.approx(
        float(np.clip((np.log1p(5000) - np.log1p(11)) / 1.0, -10, 10)), abs=0.25
    )
    assert res.loc["TE_01", "tx_cnt_peer_z"] == pytest.approx(10.0)
    assert np.isfinite(res.select_dtypes(include=[np.number]).to_numpy()).all()

    # Mutating test account value must NOT change any training account's z-score.
    df_mut = df.copy()
    df_mut.loc[df_mut["account_id"] == "TE_01", "tx_cnt"] = 1
    res_mut = compute_account_loao_peers(
        df_mut, fit_account_ids=fit_ids, min_peer_size=10, branch_min_peer_size=10
    ).set_index("account_id")
    pd.testing.assert_series_equal(
        res.loc[list(sorted(fit_ids)), "tx_cnt_branch_z"],
        res_mut.loc[list(sorted(fit_ids)), "tx_cnt_branch_z"],
    )


def test_cluster_coactivity_and_split_separated_scoring() -> None:
    txs = [
        # ACCT_1 & ACCT_2 share CP_1 and CP_2 within 30 min on CP_1 and 5h on CP_2
        _tx("T1", "ACCT_1", "CP_1", "2024-01-01 10:00:00", "C", 100.0),
        _tx("T2", "ACCT_2", "CP_1", "2024-01-01 10:30:00", "D", 100.0),
        _tx("T3", "ACCT_1", "CP_2", "2024-01-02 10:00:00", "C", 100.0),
        _tx("T4", "ACCT_2", "CP_2", "2024-01-02 15:00:00", "D", 100.0),
        # ACCT_3 & ACCT_4 share CP_3 and CP_4 far apart (> 10 days)
        _tx("T5", "ACCT_3", "CP_3", "2024-01-01 10:00:00", "C", 100.0),
        _tx("T6", "ACCT_4", "CP_3", "2024-01-20 10:00:00", "D", 100.0),
        _tx("T7", "ACCT_3", "CP_4", "2024-01-01 10:00:00", "C", 100.0),
        _tx("T8", "ACCT_4", "CP_4", "2024-01-25 10:00:00", "D", 100.0),
    ]
    accts = [
        _acct("ACCT_1", branch=101),
        _acct("ACCT_2", branch=101),
        _acct("ACCT_3", branch=202),
        _acct("ACCT_4", branch=303),
    ]
    con = _make_con(txs, accts)
    edges, cp_map = build_shared_cp_backbone(con, min_shared_cp=2, accounts_view="accounts_safe")
    assert len(edges) == 2
    assert set(cp_map["counterparty_id"]).issubset({"CP_1", "CP_2", "CP_3", "CP_4"})

    coact = compute_temporal_coactivity(con, cp_map, windows_hours=(1, 24, 168))
    c_12 = coact[(coact["account_a"] == "ACCT_1") & (coact["account_b"] == "ACCT_2")].iloc[0]
    c_34 = coact[(coact["account_a"] == "ACCT_3") & (coact["account_b"] == "ACCT_4")].iloc[0]
    assert bool(c_12["is_coactive_1h"]) is True
    assert bool(c_12["is_coactive_24h"]) is True
    assert int(c_12["coactive_cp_24h"]) == 2
    assert c_12["min_cp_gap_min"] == pytest.approx(30.0)
    assert bool(c_34["is_coactive_7d"]) is False

    comps, mems = find_connected_components(edges, cp_map_df=cp_map)
    scores_df = pd.DataFrame([
        {"account_id": "ACCT_1", "model_score": 0.90, "prediction_source": "cv_oof"},
        {"account_id": "ACCT_2", "model_score": 0.40, "prediction_source": "frozen_baseline_v1"},
        {"account_id": "ACCT_3", "model_score": 0.10, "prediction_source": "cv_oof"},
    ])
    ranked = score_clusters(comps, mems, edges, coactivity_df=coact, run_scores_df=scores_df)
    assert len(ranked) == 2
    top = ranked.iloc[0]
    bot = ranked.iloc[1]
    assert top["temporal_sync"] == pytest.approx(1.0)
    assert top["branch_concentration"] == pytest.approx(1.0)
    assert bot["temporal_sync"] == pytest.approx(0.0)
    assert bot["branch_concentration"] == pytest.approx(0.0)
    assert top["cluster_priority_score"] > bot["cluster_priority_score"]
    assert top["split_coverage"] == "mixed_reported_separately"
    assert int(top["oof_member_cnt"]) == 1
    assert top["oof_mean_score"] == pytest.approx(0.90)
    assert int(top["frozen_member_cnt"]) == 1
    assert top["frozen_mean_score"] == pytest.approx(0.40)

    # Size shrinkage separates n=2 from raw topology strength.
    assert top["size_shrinkage"] == pytest.approx(0.5)
    assert top["cluster_priority_score"] == pytest.approx(
        top["raw_topology_score"] * top["size_shrinkage"], abs=1e-4
    )

    # Missing optional coactivity/branch does not crash or return NaN.
    minimal = score_clusters(comps, mems, edges.drop(columns=["same_branch"]))
    assert minimal["cluster_priority_score"].notna().all()


def test_explain_v2_determinism_taxonomy_and_occlusion() -> None:
    rng = np.random.default_rng(7)
    n = 80
    X_df = pd.DataFrame({
        "tx_cnt": rng.integers(1, 50, size=n).astype(float),
        "distinct_cp_cnt": rng.integers(1, 25, size=n).astype(float),
        "product_family": rng.choice(["SAVINGS", "CURRENT"], size=n),
    })
    y = ((X_df["distinct_cp_cnt"] > 14) | (X_df["tx_cnt"] > 35)).astype(int)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]),
         ["tx_cnt", "distinct_cp_cnt"]),
        ("cat", Pipeline([("enc", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                 unknown_value=-1))]),
         ["product_family"]),
    ])
    X = pre.fit_transform(X_df)
    clf = HistGradientBoostingClassifier(max_iter=20, max_leaf_nodes=8, random_state=42)
    clf.fit(X, y)

    bundle = {
        "model_id": "toy_v1",
        "model_version": "1.0.0",
        "ordered_cols": ["tx_cnt", "distinct_cp_cnt", "product_family"],
        "categorical_cols": ["product_family"],
        "preprocessor": pre,
        "model": clf,
    }
    row = {"tx_cnt": 45.0, "distinct_cp_cnt": 22.0, "product_family": "SAVINGS"}
    ref = {"tx_cnt": 10.0, "distinct_cp_cnt": 5.0, "product_family": "SAVINGS"}
    occ = compute_grouped_occlusion_attribution(bundle, row, ref)
    assert occ["score_label"] == "MODEL SCORE (UNCALIBRATED)"
    assert len(occ["groups"]) == 3
    deltas = {g["group"]: g["score_delta"] for g in occ["groups"]}
    assert deltas["network_counterparty"] > 0 or deltas["cashflow_reversals"] > 0

    kwargs = dict(
        feature_row={"tx_cnt": 45, "distinct_cp_cnt": 22, "kyc_before_open_flag": 1},
        flow_row={
            "total_tx_cnt": 45,
            "distinct_cp_cnt": 22,
            "reversal_cnt": 2,
            "currency": "INR",
            "pass_through_ratio_window": 0.85,
            "matched_flow_proxy_amt": 50000.0,
            "holding_time_median_min": 25.0,
            "pt_1h_event_cnt": 3,
        },
        pattern_row={
            "reactivation_count_90d": 1,
            "peak_to_median_monthly_ratio": 4.5,
            "band_45k_50k_share": 0.30,
            "exact_repeat_amt_share": 0.2,
            "first_30d_tx_share": 0.1,
            "same_day_same_cp_multi_debit_cnt": 2,
        },
        peer_row={"tx_cnt_branch_z": 3.4, "branch_peer_level": "currency+branch_code"},
        flow_events=[{"credit_tx_id": "REAL_C1", "debit_tx_id": "REAL_D1"}],
        model_score=occ["base_score"],
        prediction_source="cv_oof",
        model_id="toy_v1",
        occlusion=occ,
    )
    d1 = build_account_explanation_v2("ACCT_TEST", **kwargs)
    d2 = build_account_explanation_v2("ACCT_TEST", **kwargs)
    assert [it["evidence_id"] for it in d1["items"]] == [it["evidence_id"] for it in d2["items"]]
    valid_types = {e.value for e in EvidenceType}
    assert all(it["evidence_type"] in valid_types for it in d1["items"])
    assert d1["evidence_by_type"]["DATA_QUALITY_WARNING"] >= 3
    all_tx_ids = {t for it in d1["items"] for t in it["source_tx_ids"]}
    assert all_tx_ids == {"REAL_C1", "REAL_D1"}

    # Network dossier check
    nd = build_network_explanation_v2(
        {
            "component_id": "COMP_00001",
            "account_count": 3,
            "counterparty_count": 4,
            "edge_count": 3,
            "density": 1.0,
            "cluster_priority_score": 0.55,
            "raw_topology_score": 0.9167,
            "size_shrinkage": 0.6,
            "shared_cp_strength": 0.75,
            "temporal_sync": 1.0,
            "branch_concentration": 1.0,
            "split_coverage": "mixed_reported_separately",
            "oof_member_cnt": 2,
            "oof_mean_score": 0.85,
            "frozen_member_cnt": 1,
            "frozen_mean_score": 0.62,
        },
        shared_cp_sample=["CP_1", "CP_2"],
    )
    assert nd["evidence_count"] == 4
    assert "never averaged" in nd["items"][2]["limitation"]
