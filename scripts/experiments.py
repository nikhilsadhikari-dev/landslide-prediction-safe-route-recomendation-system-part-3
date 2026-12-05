"""Stage 1b: improvement experiments on LightGBM under spatial CV.

  * feature-group ablations (what actually carries signal?)
  * sample weighting toward GEE-sourced events (the feature source production will match)
  * monotonic constraints (physically sensible, more robust when extrapolating)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from landslide.config import RAIN_AGG_COLS, RAIN_DAY_COLS, REPORT_DIR, SOIL_COLS
from landslide.data import load_dataset, make_folds
from landslide.features import LandslideFeatureBuilder
from landslide.metrics import classification_report, pair_accuracy
from landslide.models import build_estimator

df = load_dataset()
y = df["label"].to_numpy()
src = df["event_id"].map(df[df.label == 1].set_index("event_id")["static_source"]).to_numpy()
folds = make_folds(df, "spatial")
cache = []
for tr, te in folds:
    fb = LandslideFeatureBuilder().fit(df.iloc[tr])
    cache.append((tr, te, fb.transform(df.iloc[tr]), fb.transform(df.iloc[te])))
cols = list(cache[0][2].columns)
RAIN = [c for c in cols if c.startswith("rain") or c in ("log_rain_total", "slope_x_rain", "relief_x_rain")]
GROUPS = {
    "all": [],
    "-rain": RAIN,
    "-soil": SOIL_COLS + ["fines_frac", "clay_sand_ratio"],
    "-landcover": [c for c in cols if c.startswith("lc_") or c == "landcover"],
    "-abs_lat": ["abs_lat"],
    "-grid_terrain": ["elev", "slope500", "relief1km", "relief_per_slope"],
}
rows = []


def run(tag, drop=(), weight=None, params=None):
    oof = np.zeros(len(y))
    for tr, te, Xtr, Xte in cache:
        keep = [c for c in Xtr.columns if c not in drop]
        m = build_estimator("lightgbm", params)
        m.fit(Xtr[keep], y[tr], sample_weight=None if weight is None else weight[tr])
        oof[te] = m.predict_proba(Xte[keep])[:, 1]
    r = classification_report(y, oof)
    g = src == "gee"
    rows.append({"experiment": tag, "roc_auc": r["roc_auc"], "log_loss": r["log_loss"], "brier": r["brier"],
                 "pair_acc": pair_accuracy(df, oof), "auc_gee_subset": roc_auc_score(y[g], oof[g])})
    print(rows[-1], flush=True)


for name, drop in GROUPS.items():
    run(f"ablation {name}", drop)
for wgee in [2.0, 4.0]:
    run(f"weight gee x{wgee}", weight=np.where(src == "gee", wgee, 1.0))
# Monotone: risk non-decreasing in slope / relief / short-term rain.
mono = [1 if c in ("slope_degrees", "slope500", "relief1km", "rain_3d", "rain_api", "rain_total_7d") else 0 for c in cols]
run("monotone constraints", params={"monotone_constraints": mono, "monotone_constraints_method": "advanced"})
pd.DataFrame(rows).to_csv(REPORT_DIR / "experiments.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
