"""Feature-group ablation ladder: from the phase-2 baseline (19 features) to the full model.

Same model (XGBoost, default hyper-parameters) at every step, so each AUC gain is attributable
to the features added. Evaluated three ways: the phase-2 style 80/20 event-grouped hold-out,
5-fold event-grouped CV, and 5-fold spatial-block CV.

    python scripts/ablation_ladder.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from landslide.config import RAIN_AGG_COLS, RAIN_DAY_COLS, REPORT_DIR, SOIL_COLS
from landslide.data import load_dataset, make_folds
from landslide.features import LandslideFeatureBuilder
from landslide.metrics import pair_accuracy
from landslide.models import build_estimator

BASE19 = ["elevation", "slope_degrees"] + SOIL_COLS + RAIN_DAY_COLS + RAIN_AGG_COLS
LADDER = [
    ("L0 phase-2 baseline (19 features)", BASE19),
    ("L1 + 1 km terrain (elev, slope500, relief1km)", BASE19 + ["elev", "slope500", "relief1km"]),
    ("L2 + landcover", BASE19 + ["elev", "slope500", "relief1km", "landcover"]),
    ("L3 + engineered features + |lat| (full)", None),
]


def run(df, splits):
    """Fit the feature builder per fold once, then evaluate every ladder step on cached matrices."""
    cache = []
    for tr, te in splits:
        fb = LandslideFeatureBuilder().fit(df.iloc[tr])
        cache.append((tr, te, fb.transform(df.iloc[tr]), fb.transform(df.iloc[te])))
    out = []
    for name, cols in LADDER:
        p = np.full(len(df), np.nan)
        for tr, te, Xtr, Xte in cache:
            c = cols or list(Xtr.columns)
            m = build_estimator("xgboost").fit(Xtr[c], df.label.iloc[tr])
            p[te] = m.predict_proba(Xte[c])[:, 1]
        idx = ~np.isnan(p)
        y, q = df.label.to_numpy()[idx], p[idx]
        out.append({"step": name, "n_features": len(cols or cache[0][2].columns),
                    "roc_auc": roc_auc_score(y, q), "accuracy": accuracy_score(y, q >= .5),
                    "mcc": matthews_corrcoef(y, q >= .5), "pair_acc": pair_accuracy(df[idx], q)})
    return out


def main():
    t0 = time.time()
    df = load_dataset()
    print(f"{len(df)} rows, {df.event_id.nunique()} events", flush=True)
    hold = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, df.label, df.event_id))
    rows = []
    for scheme, splits in [("holdout_event_80_20", [hold]), ("event_cv5", make_folds(df, "event")),
                           ("spatial_cv5", make_folds(df, "spatial"))]:
        for r in run(df, splits):
            r["validation"] = scheme
            rows.append(r)
            print(scheme, r, flush=True)
    res = pd.DataFrame(rows)
    REPORT_DIR.mkdir(exist_ok=True)
    res.to_csv(REPORT_DIR / "ablation_ladder.csv", index=False)
    print(res.pivot(index="step", columns="validation", values="roc_auc").round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
