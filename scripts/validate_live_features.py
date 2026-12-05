"""Calibrate + validate live (public-data) features against the training dataset.

Samples GEE-sourced events (both the landslide and its paired non-landslide point), recomputes
terrain/landcover/soil from the free sources in landslide.geodata, and reports for each terrain
feature several candidate definitions (correlation, median bias) so the closest one is used.
Finally scores the model on live features vs. dataset features for the same rows (rain kept from
the dataset so only the static-feature pipeline is compared).

    python scripts/validate_live_features.py [--events 150]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from landslide.config import REPORT_DIR, SOIL_COLS
from landslide.data import load_dataset
from landslide.geodata import M_PER_DEG, GeoDataProvider
from landslide.metrics import pair_accuracy
from landslide.predictor import get_predictor


def candidates(g: GeoDataProvider, lat, lon) -> pd.DataFrame:
    """Several plausible definitions for each terrain variable, per point."""
    s, n, w, e = lat - 0.03, lat + 0.03, lon - 0.03, lon + 0.03
    z, (ox, oy, px) = g._dem_mosaic(s, w, n, e)
    r0, r1 = int((oy - n) / px), int(math.ceil((oy - s) / px))
    c0, c1 = int((w - ox) / px), int(math.ceil((e - ox) / px))
    z = z[max(r0, 0):r1, max(c0, 0):c1]
    top, left = oy - max(r0, 0) * px, ox + max(c0, 0) * px
    dy = px * M_PER_DEG
    dx = dy * max(math.cos(math.radians(lat)), 1e-6)
    i = int(round((top - lat) / px - 0.5)); j = int(round((lon - left) / px - 0.5))
    s90 = g._horn(z, 1, dx, dy)
    out = {"elevation": float(ndimage.map_coordinates(z, [[(top - lat) / px - 0.5], [(lon - left) / px - 0.5]], order=1)[0])}
    out["slope90_point"] = s90[i, j]
    out["slope90_max3"] = ndimage.maximum_filter(s90, 3)[i, j]
    for size, tag in [(3, "270"), (6, "500"), (11, "1km")]:
        out[f"slope90_mean{tag}"] = ndimage.uniform_filter(s90, size)[i, j]
        out[f"elev_mean{tag}"] = ndimage.uniform_filter(z, size)[i, j]
    out["slope_horn500_smooth"] = g._horn(ndimage.uniform_filter(z, 6), 6, dx, dy)[i, j]
    out["slope_horn500"] = g._horn(z, 6, dx, dy)[i, j]
    for rad in (500, 1000):
        r = max(1, round(rad / dy))
        fp = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
        out[f"relief_r{rad}"] = (ndimage.maximum_filter(z, footprint=fp) - ndimage.minimum_filter(z, footprint=fp))[i, j]
        box = np.ones((2 * r + 1, 2 * r + 1), bool)
        out[f"relief_box{rad}"] = (ndimage.maximum_filter(z, footprint=box) - ndimage.minimum_filter(z, footprint=box))[i, j]
    return pd.Series(out)


def main(n_events: int):
    t0 = time.time()
    df = load_dataset()
    src = df["event_id"].map(df[df.label == 1].set_index("event_id")["static_source"])
    ev = df.loc[src == "gee", "event_id"].drop_duplicates().sample(n_events, random_state=0)
    sub = df[df.event_id.isin(ev)].reset_index(drop=True)
    g = GeoDataProvider()
    with ThreadPoolExecutor(max_workers=8) as ex:
        cand = pd.DataFrame(list(ex.map(lambda r: candidates(g, r.latitude, r.longitude), sub.itertuples())))
    print(f"terrain candidates for {len(sub)} points in {time.time() - t0:.0f}s", flush=True)

    rows = []
    targets = {"elevation": ["elevation"], "slope_degrees": [c for c in cand if c.startswith("slope")],
               "elev": [c for c in cand if c.startswith("elev")], "slope500": [c for c in cand if c.startswith("slope")],
               "relief1km": [c for c in cand if c.startswith("relief")]}
    best = {}
    for tgt, cols in targets.items():
        y = sub[tgt].to_numpy(float)
        for c in cols:
            x = cand[c].to_numpy(float)
            m = ~np.isnan(x) & ~np.isnan(y)
            rows.append({"target": tgt, "candidate": c, "corr": np.corrcoef(x[m], y[m])[0, 1],
                         "median_ratio": np.median(x[m] + 1) / np.median(y[m] + 1),
                         "mae": np.mean(np.abs(x[m] - y[m]))})
        cand_rows = [r for r in rows if r["target"] == tgt]
        best[tgt] = min(cand_rows, key=lambda r: r["mae"])["candidate"]
    rep = pd.DataFrame(rows).round(3)
    print(rep.to_string(index=False))
    print("best by MAE:", best)

    lc = g.landcover(sub.latitude, sub.longitude)
    soil = g.soil(sub.latitude, sub.longitude)
    from landslide.features import clean_landcover
    lc_agree = float((lc == clean_landcover(sub.landcover).to_numpy()).mean())
    soil_corr = {c: float(np.corrcoef(soil[c][sub[c].notna() & soil[c].notna()],
                                      sub[c][sub[c].notna() & soil[c].notna()])[0, 1]) for c in SOIL_COLS}
    print("landcover agreement", round(lc_agree, 3), "soil corr", {k: round(v, 3) for k, v in soil_corr.items()})

    # Model performance: dataset features vs live features (rain kept from the dataset).
    pred = get_predictor()
    live = sub.copy()
    for tgt, c in best.items():
        live[tgt] = cand[c].to_numpy()
    live["landcover"] = lc
    for c in SOIL_COLS:
        live[c] = soil[c].to_numpy()
    prod = sub.copy()
    ter = pd.concat([g.terrain(sub.latitude.iloc[i:i + 1], sub.longitude.iloc[i:i + 1]) for i in range(len(sub))],
                    ignore_index=True)
    for c in ter.columns:
        prod[c] = ter[c].to_numpy()
    prod["landcover"] = lc
    for c in SOIL_COLS:
        prod[c] = soil[c].to_numpy()
    terrain_check = {c: {"corr": float(np.corrcoef(ter[c], sub[c].fillna(sub[c].median()))[0, 1]),
                         "median_ratio": float(np.median(ter[c] + 1) / np.median(sub[c].dropna() + 1))}
                     for c in ter.columns}
    print("production terrain vs dataset:", json.dumps(terrain_check, indent=1))
    p_prod = pred.model.predict_proba(prod)[:, 1]
    p_ds = pred.model.predict_proba(sub)[:, 1]
    p_live = pred.model.predict_proba(live)[:, 1]
    res = {"n_points": len(sub), "best_definitions": best, "landcover_agreement": lc_agree, "soil_corr": soil_corr,
           "auc_dataset_features": roc_auc_score(sub.label, p_ds), "auc_live_features": roc_auc_score(sub.label, p_live),
           "pair_acc_dataset": pair_accuracy(sub, p_ds), "pair_acc_live": pair_accuracy(sub, p_live),
           "prob_corr_live_vs_dataset": float(np.corrcoef(p_ds, p_live)[0, 1]),
           "production_terrain_check": terrain_check,
           "auc_production_pipeline": roc_auc_score(sub.label, p_prod),
           "pair_acc_production": pair_accuracy(sub, p_prod),
           "note": "dataset-feature AUC is in-sample (these rows were in training); the live/production AUCs "
                   "measure how well the model works when fed features from the free public sources"}
    print(json.dumps(res, indent=1))
    REPORT_DIR.mkdir(exist_ok=True)
    rep.to_csv(REPORT_DIR / "live_feature_candidates.csv", index=False)
    (REPORT_DIR / "live_feature_validation.json").write_text(json.dumps(res, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=150)
    main(ap.parse_args().events)
