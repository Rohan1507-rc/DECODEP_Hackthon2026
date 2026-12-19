"""Fair fixed-budget benchmark of bipartite counterparty similarity metrics on NFPC.

Compares 4 edge-weighting metrics on the SAME shared-counterparty candidate
universe (`min_shared_cp=2` and `min_shared_cp=3`) against all 263 labelled
training mules:
1. `shared_cp_cnt`
2. `jaccard`
3. `adamic_adar`
4. `resource_allocation`

Evaluates at fixed investigation budgets:
- Top 20 clusters (ranked by mean edge similarity)
- Top 100 accounts (ranked by max incident edge similarity)
- Top 240 accounts (ranked by max incident edge similarity)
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
    base_rate = total_mules / len(train_labels)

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
                .sort_values([metric, "account_id"], ascending=[False, True])
            )
            ranked_accts = acct_scores["account_id"].astype(str).tolist()

            comp_scores = (
                edges_df.groupby("component_id", as_index=False)[metric]
                .mean()
                .sort_values([metric, "component_id"], ascending=[False, True])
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

    tr = lbl_df.merge(feat_df, on="account_id", how="inner")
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
        order = np.argsort(-sv)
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

    payload = {
        "benchmark": "counterparty_similarity_and_rules_baseline",
        "train_accounts": len(train_labels),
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
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "note": (
            "Evaluated strictly on the 24,023 labelled training accounts (263 mules). "
            "Test accounts are unlabelled and excluded from precision/recall denominators."
        ),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
