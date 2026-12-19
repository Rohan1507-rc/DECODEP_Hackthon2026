"""Fair fixed-budget benchmark of bipartite counterparty similarity metrics on NFPC.

Compares 4 edge-weighting metrics on the SAME shared-counterparty candidate
universe (`min_shared_cp=2` and `min_shared_cp=3`) against all 263 labelled
training mules, computes the Rules Heuristic 5-fold CV + pooled OOF metrics
with explicit tie handling, and measures exact ML (HGB-114 Top 240) vs
Graph (Adamic-Adar Top 240) overlap on the same 24,023 eligible training accounts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from aml.nfpc_cluster_risk import build_shared_cp_backbone, find_connected_components

DATA_ROOT = Path(r"D:\MULEGUARD_DATA\nfpc")
TX_PARQUET = DATA_ROOT / "parquet" / "transactions.parquet"
OOF_CSV = DATA_ROOT / "models" / "nfpc_baseline_oof.csv"
RAW_LABELS = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main\EDA-Phase-1\train_labels.csv"
)
OUT_JSON = DATA_ROOT / "intelligence" / "counterparty_similarity_benchmark.json"

METRICS = ("shared_cp_cnt", "jaccard", "adamic_adar", "resource_allocation")


def _eval_budget(
    ranked_accounts: list[str],
    train_labels: dict[str, int],
    budget: int,
    total_mules: int,
    base_rate: float,
) -> dict:
    train_ranked = [a for a in ranked_accounts if a in train_labels][:budget]
    reviewed = len(train_ranked)
    mules = sum(train_labels[a] for a in train_ranked)
    prec = mules / reviewed if reviewed > 0 else 0.0
    rec = mules / total_mules if total_mules > 0 else 0.0
    lift = (prec / base_rate) if (base_rate > 0 and reviewed > 0) else 0.0
    return {
        "budget": budget,
        "train_accounts_reviewed": reviewed,
        "mules_identified": mules,
        "precision": round(prec, 5),
        "recall_of_263": round(rec, 5),
        "lift": round(lift, 3),
    }


def _rank_desc(account_ids: pd.Series, scores: np.ndarray) -> list[str]:
    df = pd.DataFrame({"account_id": account_ids.astype(str), "score": scores})
    df = df.sort_values(["score", "account_id"], ascending=[False, True], kind="mergesort")
    return df["account_id"].tolist()


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    customer_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Customer-clustered stratified bootstrap 95% CIs for pooled OOF ROC-AUC and PR-AUC.

    Resamples `customer_id` clusters (stratified by whether the customer has >=1
    labelled mule account) so sibling accounts owned by the same customer are
    drawn together, matching `StratifiedGroupKFold(customer_id)`.
    """
    rng = np.random.default_rng(seed)
    cust_to_indices: dict[str, list[int]] = {}
    for idx, cid in enumerate(customer_ids):
        cust_to_indices.setdefault(str(cid), []).append(idx)

    pos_clusters: list[np.ndarray] = []
    neg_clusters: list[np.ndarray] = []
    for idxs in cust_to_indices.values():
        arr = np.asarray(idxs, dtype=int)
        if np.any(y_true[arr] == 1):
            pos_clusters.append(arr)
        else:
            neg_clusters.append(arr)

    n_pos = len(pos_clusters)
    n_neg = len(neg_clusters)
    rocs = np.empty(n_boot, dtype=float)
    prs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        p_pick = rng.integers(0, n_pos, size=n_pos)
        n_pick = rng.integers(0, n_neg, size=n_neg)
        idx = np.concatenate(
            [pos_clusters[j] for j in p_pick] + [neg_clusters[j] for j in n_pick]
        )
        yb = y_true[idx]
        sb = y_score[idx]
        rocs[i] = roc_auc_score(yb, sb)
        prs[i] = average_precision_score(yb, sb)
    return {
        "roc_auc_ci95": {
            "low": round(float(np.percentile(rocs, 2.5)), 4),
            "high": round(float(np.percentile(rocs, 97.5)), 4),
        },
        "pr_auc_ci95": {
            "low": round(float(np.percentile(prs, 2.5)), 4),
            "high": round(float(np.percentile(prs, 97.5)), 4),
        },
        "n_bootstrap": n_boot,
        "seed": seed,
        "clustering": "customer_id",
        "n_customer_clusters": n_pos + n_neg,
        "n_positive_clusters": n_pos,
        "methodology": (
            "Customer-clustered stratified bootstrap on pooled OOF predictions "
            "(reflects evaluation-sample uncertainty, not fold retraining variance)."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=2")
    con.execute(
        f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{TX_PARQUET.as_posix()}')"
    )
    lbl_df = con.execute(
        f"SELECT account_id, is_mule::INT AS y FROM read_csv_auto('{RAW_LABELS.as_posix()}')"
    ).df()
    train_labels = dict(
        zip(lbl_df["account_id"].astype(str), lbl_df["y"].astype(int), strict=False)
    )
    total_mules = int(sum(train_labels.values()))
    n_train = len(train_labels)
    base_rate = total_mules / n_train

    cp_pop = con.execute(
        """
        WITH bip AS (SELECT DISTINCT account_id, counterparty_id FROM transactions),
             deg AS (SELECT counterparty_id, count(*) AS acct_deg FROM bip GROUP BY 1)
        SELECT
            count(*) AS total_cps,
            sum(CASE WHEN acct_deg >= 2 THEN 1 ELSE 0 END) AS shared_cps_ge2,
            sum(CASE WHEN acct_deg >= 3 THEN 1 ELSE 0 END) AS shared_cps_ge3,
            quantile_cont(acct_deg, 0.50) AS median_deg,
            quantile_cont(acct_deg, 0.99) AS p99_deg,
            max(acct_deg) AS max_deg
        FROM deg
        """
    ).fetchall()[0]

    results_by_tier: dict[str, dict] = {}
    ranked_aa_by_tier: dict[int, list[str]] = {}
    for min_cp in (2, 3):
        edges_df, cp_map = build_shared_cp_backbone(
            con, tx_source="transactions", min_shared_cp=min_cp
        )
        comps_df, mems_df = find_connected_components(edges_df, cp_map_df=cp_map)
        acct_to_comp = dict(
            zip(
                mems_df["account_id"].astype(str),
                mems_df["component_id"].astype(str),
                strict=False,
            )
        )
        edges_df["component_id"] = edges_df["account_a"].astype(str).map(acct_to_comp)

        tier_res: dict[str, dict] = {}
        for metric in METRICS:
            a_side = edges_df[["account_a", metric]].rename(columns={"account_a": "account_id"})
            b_side = edges_df[["account_b", metric]].rename(columns={"account_b": "account_id"})
            acct_scores = (
                pd.concat([a_side, b_side], ignore_index=True)
                .groupby("account_id", as_index=False)[metric]
                .max()
                .sort_values([metric, "account_id"], ascending=[False, True], kind="mergesort")
            )
            ranked_accts = acct_scores["account_id"].astype(str).tolist()
            if metric == "adamic_adar":
                ranked_aa_by_tier[min_cp] = [a for a in ranked_accts if a in train_labels]

            comp_scores = (
                edges_df.groupby("component_id", as_index=False)[metric]
                .mean()
                .sort_values([metric, "component_id"], ascending=[False, True], kind="mergesort")
                .head(20)
            )
            top20_cids = set(comp_scores["component_id"].astype(str))
            top20_accts = (
                mems_df.loc[mems_df["component_id"].isin(top20_cids), "account_id"]
                .astype(str)
                .tolist()
            )
            top20_train = [a for a in top20_accts if a in train_labels]
            top20_mules = sum(train_labels[a] for a in top20_train)
            top20_prec = top20_mules / len(top20_train) if top20_train else 0.0

            tier_res[metric] = {
                "top_20_clusters": {
                    "total_cluster_accounts": len(top20_accts),
                    "train_accounts_reviewed": len(top20_train),
                    "mules_identified": top20_mules,
                    "precision": round(top20_prec, 5),
                    "recall_of_263": round(top20_mules / total_mules, 5),
                    "lift": round(top20_prec / base_rate, 3) if top20_train else 0.0,
                },
                "top_100_accounts": _eval_budget(
                    ranked_accts, train_labels, 100, total_mules, base_rate
                ),
                "top_240_accounts": _eval_budget(
                    ranked_accts, train_labels, 240, total_mules, base_rate
                ),
                "coverage_train_accounts": int(
                    sum(1 for a in ranked_accts if a in train_labels)
                ),
            }

        results_by_tier[f"min_shared_cp_{min_cp}"] = {
            "total_edges": int(len(edges_df)),
            "total_components": int(len(comps_df)),
            "total_accounts_in_backbone": int(len(mems_df)),
            "metrics": tier_res,
        }

    feat_pq = (DATA_ROOT / "features" / "account_features.parquet").as_posix()
    feat_df = con.execute(
        f"SELECT account_id, customer_id, distinct_cp_cnt, near_50k_structuring_share, "
        f"rapid_pass_through_cnt FROM read_parquet('{feat_pq}')"
    ).df()
    con.close()

    tr = lbl_df.merge(feat_df, on="account_id", how="inner").sort_values(
        "account_id", kind="mergesort"
    )
    rule_score = (
        0.50 * np.clip(tr["distinct_cp_cnt"].fillna(0).to_numpy(float) / 60.0, 0.0, 1.0)
        + 0.30
        * np.clip(
            tr["near_50k_structuring_share"].fillna(0).to_numpy(float) / 0.25, 0.0, 1.0
        )
        + 0.20 * np.clip(tr["rapid_pass_through_cnt"].fillna(0).to_numpy(float) / 10.0, 0.0, 1.0)
    )
    sgkf = StratifiedGroupKFold(n_splits=5)
    y_all = tr["y"].to_numpy(int)
    groups = tr["customer_id"].astype(str).to_numpy()
    fold_stats: list[dict] = []
    for _tr_idx, va_idx in sgkf.split(tr, y_all, groups):
        yv = y_all[va_idx]
        sv = rule_score[va_idx]
        pred = (sv >= 0.5).astype(int)
        # Deterministic tie-breaking: (-score, account_id)
        va_accts = tr.iloc[va_idx]["account_id"].astype(str).to_numpy()
        order = np.lexsort((va_accts, -sv))
        k1 = max(1, int(round(len(yv) * 0.01)))
        k5 = max(1, int(round(len(yv) * 0.05)))
        pos_v = int(yv.sum())
        fold_stats.append({
            "roc_auc": float(roc_auc_score(yv, sv)),
            "pr_auc": float(average_precision_score(yv, sv)),
            "precision": float(precision_score(yv, pred, zero_division=0)),
            "recall": float(recall_score(yv, pred, zero_division=0)),
            "f1": float(f1_score(yv, pred, zero_division=0)),
            "recall_at_1pct": float(yv[order[:k1]].sum() / pos_v),
            "precision_at_1pct": float(yv[order[:k1]].sum() / k1),
            "recall_at_5pct": float(yv[order[:k5]].sum() / pos_v),
            "precision_at_5pct": float(yv[order[:k5]].sum() / k5),
        })

    rules_agg = {
        k: {
            "mean": round(float(np.mean([f[k] for f in fold_stats])), 4),
            "std": round(float(np.std([f[k] for f in fold_stats], ddof=1)), 4),
        }
        for k in fold_stats[0]
    }
    rules_ranked = _rank_desc(tr["account_id"], rule_score)
    rules_top240 = _eval_budget(rules_ranked, train_labels, 240, total_mules, base_rate)
    # Inspect rules-score ties at Top-240 boundary and >= 0.5 threshold
    sorted_scores = np.sort(rule_score)[::-1]
    boundary_score = float(sorted_scores[239])
    ties_at_top240 = int((rule_score == boundary_score).sum())
    rules_pooled = {
        "pooled_oof_roc_auc": round(float(roc_auc_score(y_all, rule_score)), 4),
        "pooled_oof_pr_auc": round(float(average_precision_score(y_all, rule_score)), 4),
        "pooled_top_240": rules_top240,
        "distinct_rules_scores": int(len(np.unique(np.round(rule_score, 8)))),
        "ties_at_top240_boundary": ties_at_top240,
        "top240_boundary_score": round(boundary_score, 6),
        "accounts_ge_0_5_threshold": int((rule_score >= 0.5).sum()),
        "threshold_origin": (
            "Fixed unfitted domain thresholds (60 CPs, 0.25 near-50k share, 10 pass-throughs); "
            "not fitted on training labels."
        ),
        "tie_handling": (
            "Deterministic lexicographical tie-break (-score, account_id) via mergesort/lexsort."
        ),
    }

    # Pooled Top-240 + Review Capacity Analysis (50, 100, 240, 500) + Bootstrap 95% CIs
    oof_df = pd.read_csv(OOF_CSV).merge(
        tr[["account_id", "customer_id"]], on="account_id", how="inner"
    )
    y_oof = oof_df["is_mule"].to_numpy(int)
    oof_groups = oof_df["customer_id"].astype(str).to_numpy()
    capacities = (50, 100, 240, 500)
    pooled_by_model: dict[str, dict] = {"rules_heuristic_3": rules_pooled}
    review_capacity: dict[str, list[dict]] = {
        "rules_heuristic_3": [
            _eval_budget(rules_ranked, train_labels, cap, total_mules, base_rate)
            for cap in capacities
        ]
    }
    uncertainty_intervals: dict[str, dict] = {
        "rules_heuristic_3": _bootstrap_auc_ci(
            y_all, rule_score, groups, n_boot=1000, seed=42
        ),
    }

    ranked_by_model: dict[str, list[str]] = {"rules_heuristic_3": rules_ranked}
    for col, key in (
        ("score_dummy_stratified", "dummy_stratified"),
        ("score_logreg_all_114", "logreg_all_114"),
        ("score_hgb_all_114", "hgb_all_114"),
        ("score_hgb_no_balances_108", "hgb_no_balances_108"),
    ):
        scores_col = oof_df[col].to_numpy(float)
        ranked = _rank_desc(oof_df["account_id"], scores_col)
        ranked_by_model[key] = ranked
        pooled_by_model[key] = {
            "pooled_top_240": _eval_budget(ranked, train_labels, 240, total_mules, base_rate),
        }
        review_capacity[key] = [
            _eval_budget(ranked, train_labels, cap, total_mules, base_rate)
            for cap in capacities
        ]
        if key != "dummy_stratified":
            uncertainty_intervals[key] = _bootstrap_auc_ci(
                y_oof, scores_col, oof_groups, n_boot=1000, seed=42
            )

    # Exact ML (HGB-114 Top 240) vs Graph (Adamic-Adar min_shared_cp=2 Top 240) overlap
    ml_ranked_all = ranked_by_model["hgb_all_114"]
    graph_train_ranked = [a for a in ranked_aa_by_tier[2] if a in train_labels]
    ml_top240_list = ml_ranked_all[:240]
    graph_top240_list = graph_train_ranked[:240]
    ml_set = set(ml_top240_list)
    graph_set = set(graph_top240_list)
    both_set = ml_set & graph_set
    ml_only_set = ml_set - graph_set
    graph_only_set = graph_set - ml_set
    combined_set = ml_set | graph_set

    ml_mules = sum(train_labels[a] for a in ml_set)
    graph_mules = sum(train_labels[a] for a in graph_set)
    both_mules = sum(train_labels[a] for a in both_set)
    ml_only_mules = sum(train_labels[a] for a in ml_only_set)
    graph_only_mules = sum(train_labels[a] for a in graph_only_set)
    combined_mules = sum(train_labels[a] for a in combined_set)

    # Fixed-Budget Graph Reranking Experiment (total budget = 240)
    fixed_budget_strategies = []
    for label, ml_keep_n, graph_add_n in (
        ("ML Top 240 (Baseline)", 240, 0),
        ("ML Top 200 + Graph 40", 200, 40),
        ("ML Top 190 + Graph 50", 190, 50),
        ("ML Top 150 + Graph 90", 150, 90),
    ):
        ml_keep = ml_ranked_all[:ml_keep_n]
        ml_keep_set = set(ml_keep)
        graph_add = [a for a in graph_train_ranked if a not in ml_keep_set][:graph_add_n]
        queue = ml_keep + graph_add
        queue_set = set(queue)
        displaced = [a for a in ml_top240_list if a not in queue_set]
        gained = [a for a in queue if a not in ml_set]
        mules_cap = sum(train_labels[a] for a in queue)
        mules_displaced = sum(train_labels[a] for a in displaced)
        mules_gained = sum(train_labels[a] for a in gained)
        prec = mules_cap / len(queue) if queue else 0.0
        rec = mules_cap / total_mules if total_mules else 0.0
        fixed_budget_strategies.append({
            "strategy": label,
            "ml_slots": ml_keep_n,
            "graph_slots": len(graph_add),
            "accounts_reviewed": len(queue),
            "mules_captured": mules_cap,
            "precision": round(prec, 5),
            "recall_of_263": round(rec, 5),
            "lift": round((prec / base_rate) if base_rate > 0 else 0.0, 3),
            "unique_additional_accounts": len(gained),
            "additional_mules_found": mules_gained,
            "accounts_displaced_from_ml_queue": len(displaced),
            "ml_mules_displaced": mules_displaced,
            "net_mule_delta_vs_ml_240": mules_cap - ml_mules,
        })

    overlap_summary = {
        "eligible_population": n_train,
        "total_labelled_mules": total_mules,
        "base_rate": round(base_rate, 6),
        "ml_model": "hgb_all_114 (cv_oof Top 240)",
        "graph_method": "adamic_adar (min_shared_cp >= 2, Top 240 training accounts)",
        "ml_top_240_accounts": len(ml_set),
        "graph_top_240_accounts": len(graph_set),
        "accounts_in_both": len(both_set),
        "combined_unique_accounts_reviewed": len(combined_set),
        "mules_by_ml": ml_mules,
        "mules_by_graph": graph_mules,
        "mules_by_both": both_mules,
        "mules_only_by_ml": ml_only_mules,
        "mules_only_by_graph": graph_only_mules,
        "combined_unique_mules": combined_mules,
        "ml_metrics": {
            "precision": round(ml_mules / len(ml_set), 5),
            "recall_of_263": round(ml_mules / total_mules, 5),
            "lift": round((ml_mules / len(ml_set)) / base_rate, 3),
        },
        "graph_metrics": {
            "precision": round(graph_mules / len(graph_set), 5),
            "recall_of_263": round(graph_mules / total_mules, 5),
            "lift": round((graph_mules / len(graph_set)) / base_rate, 3),
        },
        "combined_metrics": {
            "precision": round(combined_mules / len(combined_set), 5),
            "recall_of_263": round(combined_mules / total_mules, 5),
            "lift": round((combined_mules / len(combined_set)) / base_rate, 3),
            "unique_incremental_mules_from_graph": graph_only_mules,
            "unique_incremental_recall_pp": round((graph_only_mules / total_mules) * 100.0, 3),
        },
    }

    payload = {
        "benchmark": "counterparty_similarity_and_rules_baseline",
        "train_accounts": n_train,
        "train_positives": total_mules,
        "base_rate": round(base_rate, 6),
        "counterparty_popularity": {
            "total_cps": int(cp_pop[0]),
            "shared_cps_ge2": int(cp_pop[1]),
            "shared_cps_ge3": int(cp_pop[2]),
            "median_acct_degree": float(cp_pop[3]),
            "p99_acct_degree": float(cp_pop[4]),
            "max_acct_degree": int(cp_pop[5]),
        },
        "tiers": results_by_tier,
        "rules_baseline_5fold_cv": rules_agg,
        "pooled_oof_by_model": pooled_by_model,
        "ml_vs_graph_overlap": overlap_summary,
        "fixed_budget_graph_experiment": {
            "eligible_population": n_train,
            "total_labelled_mules": total_mules,
            "base_rate": round(base_rate, 6),
            "budget": 240,
            "ml_source": "hgb_all_114 (cv_oof)",
            "graph_source": "adamic_adar (min_shared_cp >= 2)",
            "strategies": fixed_budget_strategies,
        },
        "review_capacity_analysis": {
            "eligible_population": n_train,
            "total_labelled_mules": total_mules,
            "base_rate": round(base_rate, 6),
            "capacities": list(capacities),
            "by_model": review_capacity,
        },
        "uncertainty_intervals": uncertainty_intervals,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "note": (
            "Evaluated strictly on the 24,023 labelled training accounts (263 mules). "
            "Test accounts are unlabelled and excluded from precision/recall denominators. "
            "Note: a difference of 1 mule at small sample sizes does not establish statistical "
            "superiority between similarity weightings."
        ),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['elapsed_sec']}s")
    print("ML vs Graph Overlap:", json.dumps(overlap_summary, indent=2))
    print("Rules pooled:", rules_pooled)


if __name__ == "__main__":
    main()
