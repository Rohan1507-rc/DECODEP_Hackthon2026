"""Evaluation for mule scoring.

Accuracy is meaningless when 2% of transfers are laundering, so we report precision and
recall of the alerts an investigator would work under a fixed budget, the
recall broken out per typology (because the model is strong on some and weak on others),
and the share of laundered value recovered, since a review team cares about money moved,
not transaction counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y_true, scores))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Brier score for probability calibration quality (lower is better)."""
    return float(brier_score_loss(y_true, probs))


def at_budget(df: pd.DataFrame, scores: np.ndarray, budget: int,
              label_col: str = "is_laundering", amount_col: str = "amount",
              currency_col: str | None = "payment_currency") -> dict:
    """Precision, recall and value recovered if the top `budget` alerts are reviewed.

    When multiple currencies are present and no FX conversion has been applied,
    `value_recall` is left as `None` (never summed across incompatible currencies)
    and exact per-currency recovery is reported in `value_recall_by_currency`.
    """
    order = np.argsort(-scores, kind="mergesort")
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[order[:budget]] = True
    y = df[label_col].to_numpy(int)
    amt = df[amount_col].to_numpy(float)

    tp = int((flagged & (y == 1)).sum())
    total_pos = int((y == 1).sum())

    if currency_col and currency_col in df.columns:
        cur = df[currency_col]
        if cur.isna().any() or (cur.astype(str).str.strip() == "").any():
            raise ValueError(f"Missing or empty values found in '{currency_col}'.")
        cur_vals = cur.astype(str).str.strip().to_numpy()
        unique_cur = sorted(set(cur_vals))
        by_cur: dict[str, float] = {}
        for c in unique_cur:
            c_mask = cur_vals == c
            total_c = amt[c_mask & (y == 1)].sum()
            rec_c = amt[flagged & c_mask & (y == 1)].sum()
            by_cur[c] = float(rec_c / total_c) if total_c else 0.0
        if len(unique_cur) == 1:
            currency_basis = unique_cur[0]
            value_recall: float | None = by_cur[unique_cur[0]]
        else:
            currency_basis = "multi_currency_unconverted"
            value_recall = None
    else:
        laundered_value = amt[y == 1].sum()
        recovered_value = amt[flagged & (y == 1)].sum()
        value_recall = float(recovered_value / laundered_value) if laundered_value else 0.0
        currency_basis = "unspecified"
        by_cur = {"UNSPECIFIED": value_recall}

    return {
        "budget": budget,
        "precision": tp / max(flagged.sum(), 1),
        "recall": tp / max(total_pos, 1),
        "value_recall": value_recall,
        "currency_basis": currency_basis,
        "value_recall_by_currency": by_cur,
    }


def per_typology_recall(df: pd.DataFrame, scores: np.ndarray, budget: int,
                        label_col: str = "is_laundering",
                        pattern_col: str = "pattern") -> pd.DataFrame:
    """Recall of laundering transfers within the top `budget` alerts, per typology."""
    if pattern_col not in df.columns:
        return pd.DataFrame()
    order = np.argsort(-scores)
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[order[:budget]] = True
    mask = (df[label_col].to_numpy() == 1) & (df[pattern_col].astype(str).to_numpy() != "")
    ld = df[mask]
    if ld.empty:
        return pd.DataFrame()
    fl = flagged[mask]
    out = (pd.DataFrame({"pattern": ld[pattern_col].to_numpy(), "flagged": fl})
           .groupby("pattern")["flagged"].agg(["sum", "count"]))
    out["recall"] = out["sum"] / out["count"]
    return out.reset_index()
