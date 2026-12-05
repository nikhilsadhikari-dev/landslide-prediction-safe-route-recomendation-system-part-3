"""Stage 1: benchmark every model family + feature ablations under spatial and event CV.

Writes reports/benchmark.csv and artifacts/oof_benchmark.parquet-like CSV for stacking.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from landslide.config import ARTIFACT_DIR, REPORT_DIR
from landslide.cv import oof_predict
from landslide.data import load_dataset, make_folds
from landslide.metrics import classification_report, pair_accuracy
from landslide.models import MODEL_NAMES, build_pipeline


def main(quick: bool = False):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    y = df["label"].to_numpy()
    print(f"rows={len(df)} events={df.event_id.nunique()}")
    folds = {"spatial": make_folds(df, "spatial"), "event": make_folds(df, "event")}

    rows, oofs = [], {}

    def run(tag, name, scheme, **fb):
        t = time.time()
        p = oof_predict(lambda: build_pipeline(name, **fb), df, folds[scheme])
        r = classification_report(y, p)
        r.update(model=name, variant=tag, cv=scheme, pair_acc=pair_accuracy(df, p), secs=round(time.time() - t, 1))
        rows.append(r)
        print(f"{tag:>22} {name:>14} {scheme:>8}  AUC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f} "
              f"pair={r['pair_acc']:.4f} brier={r['brier']:.4f} ({r['secs']}s)", flush=True)
        return p

    names = ["logreg", "lightgbm", "catboost"] if quick else MODEL_NAMES
    for name in names:
        oofs[name] = run("full", name, "spatial")
    # Leakage/optimism check: event-grouped CV lets regions appear in train and test.
    for name in ["logreg", "lightgbm", "catboost"]:
        run("full", name, "event")
    # Ablations on a strong learner.
    run("raw_only", "lightgbm", "spatial", add_engineered=False)
    run("no_point_terrain", "lightgbm", "spatial", use_point_terrain=False)

    res = pd.DataFrame(rows)
    res.to_csv(REPORT_DIR / "benchmark.csv", index=False)
    pd.DataFrame(oofs).assign(label=y, event_id=df["event_id"]).to_csv(ARTIFACT_DIR / "oof_benchmark.csv", index=False)
    print(res.sort_values("roc_auc", ascending=False)[["variant", "model", "cv", "roc_auc", "pr_auc",
                                                      "pair_acc", "brier", "f1", "secs"]].to_string(index=False))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
