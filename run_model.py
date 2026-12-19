"""Train the mule-scoring model and report where it works and where it does not.

Runs on the real IBM-AML data if present at data/aml/HI-Small_Trans.csv, else on the
schema-faithful mock. Reports transaction PR-AUC, precision/recall and value recovered
under an investigation budget, recall per typology, and the top of the account queue.

    python run_model.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from aml import aml_data, metrics, model, scoring
from aml.graph_features import prior_features


def load() -> pd.DataFrame:
    real = Path("data/aml/HI-Small_Trans.csv")
    if real.exists():
        print("Loading real IBM-AML from data/aml/ ...")
        df = aml_data.load_aml(real)
        pat = Path("data/aml/HI-Small_Patterns.txt")
        if pat.exists():
            df = aml_data.attach_patterns(df, aml_data.load_patterns(pat))
            labelled = int((df["pattern"] != "").sum())
            print(f"  attached {labelled:,} typology labels from the patterns file")
        return df
    print("Real IBM-AML not found; using the schema-faithful mock (numbers illustrative).")
    return aml_data.load_aml_frame(aml_data.mock_aml_frames(seed=7))


def main() -> None:
    df = load()
    feat, cols = prior_features(df)
    train_df, valid_df, test_df = model.time_split(feat)
    print(f"  train {len(train_df):,} | valid {len(valid_df):,} | test {len(test_df):,} "
          f"transfers; test laundering rate {test_df['is_laundering'].mean():.3%}\n")

    clf = model.train_model(train_df, cols)
    valid_raw_scores = model.score(clf, valid_df, cols)
    calibrator = model.fit_platt_calibrator(
        valid_raw_scores, valid_df["is_laundering"].to_numpy()
    )

    test_raw_scores = model.score(clf, test_df, cols)
    test_cal_probs = model.calibrate_scores(calibrator, test_raw_scores)

    y_test = test_df["is_laundering"].to_numpy()
    ap = metrics.pr_auc(y_test, test_raw_scores)
    base = float(y_test.mean())
    raw_brier = metrics.brier_score(y_test, test_raw_scores)
    cal_brier = metrics.brier_score(y_test, test_cal_probs)
    print(f"Transaction PR-AUC (ranking score) on held-out tail: {ap:.3f}  (base rate {base:.3%})")
    print(
        f"Calibration check (Platt fit on valid_df only): "
        f"raw Brier {raw_brier:.4f} (mean {test_raw_scores.mean():.3%}) -> "
        f"calibrated Brier {cal_brier:.4f} (mean {test_cal_probs.mean():.3%})"
    )

    budget = int(0.02 * len(test_df))
    b = metrics.at_budget(test_df, test_raw_scores, budget)
    if b["value_recall"] is not None:
        val_msg = f"value recovered {b['value_recall']:.1%} ({b['currency_basis']})"
    else:
        parts = ", ".join(f"{c}: {v:.1%}" for c, v in b["value_recall_by_currency"].items())
        val_msg = f"value recovered by currency (unconverted): {parts}"
    print(f"At a {budget:,}-alert budget: precision {b['precision']:.3f}, "
          f"recall {b['recall']:.3f}, {val_msg}\n")

    typ = metrics.per_typology_recall(test_df, test_raw_scores, budget)
    if not typ.empty:
        print("Recall within budget, per typology:")
        for r in typ.itertuples(index=False):
            print(f"  {r.pattern:16s} {int(r.sum):4d}/{int(r.count):<4d} = {r.recall:.0%}")
        print()

    # Anchor the elevated-score threshold on train_df base rate (never test_df) so
    # calibrated low-base-rate probabilities do not silently collapse elevated counts to 0.
    train_base = float(train_df["is_laundering"].mean())
    elev_thr = min(0.5, max(5.0 * train_base, 0.05))
    queue = scoring.account_queue(test_df, test_cal_probs, top=10, elevated_threshold=elev_thr)
    hit = int(queue["is_laundering_acct"].sum())
    print(f"Top of the account queue ({hit}/10 are laundering accounts):")
    with pd.option_context("display.max_colwidth", 55, "display.width", 200):
        print(queue[["priority", "value_moved", "concentration", "is_laundering_acct", "reasons"]]
              .head(10).to_string(index=False))


if __name__ == "__main__":
    main()
