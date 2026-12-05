"""Evaluation metrics and threshold selection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def classification_report(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, yhat)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, yhat)),
    }


def pair_accuracy(df, p) -> float:
    """Share of events whose landslide point scores higher than its matched non-landslide point.

    This is the metric the matched-pair sampling design actually supports: same date, 5–20 km
    apart — "can the model tell which of two nearby sites slid?"
    """
    tmp = df[["event_id", "label"]].copy()
    tmp["p"] = p
    piv = tmp.pivot_table(index="event_id", columns="label", values="p")
    piv = piv.dropna()
    return float(((piv[1] > piv[0]) + 0.5 * (piv[1] == piv[0])).mean())


def choose_threshold(y, p, strategy: str = "f1", min_recall: float = 0.85) -> float:
    """Pick an operating threshold on OOF predictions.

    "f1": maximise F1. "recall": highest threshold that still achieves `min_recall` — the
    safety-first choice for hazard warnings, where a missed landslide costs more than a false alarm.
    """
    y, p = np.asarray(y), np.asarray(p)
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.01, 0.99, 197)), 4))
    if strategy == "recall":
        ok = [t for t in grid if recall_score(y, p >= t) >= min_recall]
        return float(max(ok)) if ok else float(grid.min())
    scores = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])
