"""Feature engineering + leakage-safe imputation, as a single sklearn transformer.

The same fitted object is used in training, cross-validation (fit inside each fold) and
production inference, so there is no train/serve skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import BallTree

from .config import LANDCOVER_CLASSES, RAIN_AGG_COLS, RAIN_DAY_COLS, RAW_FEATURES, SOIL_COLS

EARTH_RADIUS_KM = 6371.0
API_DECAY = 0.85  # antecedent precipitation index decay per day


def clean_landcover(lc: pd.Series) -> pd.Series:
    """Snap landcover to valid ESA WorldCover class codes.

    The raw column stores e.g. 10.000000000000002 for some positives only (a float artefact of a
    different extraction path). Left as-is, a tree model can read the label off the float
    representation, so we snap every value to the nearest valid class.
    """
    classes = np.array(LANDCOVER_CLASSES, dtype=float)
    vals = pd.to_numeric(lc, errors="coerce").to_numpy(dtype=float)
    out = np.full_like(vals, np.nan)
    ok = ~np.isnan(vals)
    out[ok] = classes[np.abs(vals[ok, None] - classes[None, :]).argmin(axis=1)]
    return pd.Series(out, index=lc.index)


class LandslideFeatureBuilder(BaseEstimator, TransformerMixin):
    """Imputes and engineers features from the raw physical inputs.

    * Soil gaps are filled from the k nearest locations that do have SoilGrids values
      (haversine BallTree), not a global median. A median fill would create a tell-tale
      constant that occurs more often in positives (12.7% missing vs 4.8%), which is leakage.
    * No missing-value indicator columns are emitted, for the same reason.
    * Rain gaps are filled from the 7-day aggregates where possible, then the training median.
    """

    def __init__(self, k_neighbors: int = 5, add_engineered: bool = True, use_point_terrain: bool = True):
        self.k_neighbors = k_neighbors
        self.add_engineered = add_engineered
        self.use_point_terrain = use_point_terrain

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y=None):
        X = self._prep(X)
        has_soil = X[SOIL_COLS].notna().all(axis=1).to_numpy()
        ref = X.loc[has_soil]
        self.soil_ref_ = ref[SOIL_COLS].to_numpy(dtype=float)
        self.soil_tree_ = BallTree(np.radians(ref[["latitude", "longitude"]].to_numpy(dtype=float)),
                                   metric="haversine")
        self.medians_ = X[RAW_FEATURES].median(numeric_only=True).to_dict()
        self.feature_names_ = list(self.transform(X.head(5)).columns)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._prep(X)
        X = self._impute_soil(X)
        X = self._impute_rain(X)
        if X["slope_degrees"].isna().any():
            X["slope_degrees"] = X["slope_degrees"].fillna(X["slope500"])
        if X["elevation"].isna().any():
            X["elevation"] = X["elevation"].fillna(X["elev"])
        for c in RAW_FEATURES:
            if X[c].isna().any():
                X[c] = X[c].fillna(self.medians_.get(c, 0.0))

        out = X[RAW_FEATURES].copy()
        if self.add_engineered:
            out = pd.concat([out, self._engineer(X)], axis=1)
        out["abs_lat"] = X["latitude"].abs()
        if not self.use_point_terrain:
            out = out.drop(columns=["elevation", "slope_degrees", "slope_local_minus_500",
                                    "elev_point_minus_grid"], errors="ignore")
        return out.astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _prep(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in ["latitude", "longitude"] + RAW_FEATURES:
            if c not in X.columns:
                X[c] = np.nan
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X["landcover"] = clean_landcover(X["landcover"])
        return X

    def _impute_soil(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = X[SOIL_COLS].isna().any(axis=1).to_numpy()
        if not missing.any() or len(self.soil_ref_) == 0:
            return X
        k = min(self.k_neighbors, len(self.soil_ref_))
        q = np.radians(X.loc[missing, ["latitude", "longitude"]].fillna(0).to_numpy(dtype=float))
        dist, idx = self.soil_tree_.query(q, k=k)
        w = 1.0 / (dist * EARTH_RADIUS_KM + 1.0)  # inverse-distance weighting
        est = (self.soil_ref_[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1, keepdims=True)
        sub = X.loc[missing, SOIL_COLS].to_numpy(dtype=float)
        sub = np.where(np.isnan(sub), est, sub)
        X.loc[missing, SOIL_COLS] = sub
        return X

    @staticmethod
    def _impute_rain(X: pd.DataFrame) -> pd.DataFrame:
        days = X[RAIN_DAY_COLS]
        if days.isna().any().any():
            # A missing day is replaced by the mean of the observed days in that window.
            row_mean = days.mean(axis=1)
            X[RAIN_DAY_COLS] = days.apply(lambda col: col.fillna(row_mean))
        d = X[RAIN_DAY_COLS]
        fills = {
            "rain_total_7d": d.sum(axis=1, min_count=1),
            "rain_mean_7d": d.mean(axis=1),
            "rain_max_7d": d.max(axis=1),
            "rain_std_7d": d.std(axis=1, ddof=0),
            "rainy_days_7d": (d >= 1.0).sum(axis=1),
        }
        for c in RAIN_AGG_COLS:
            X[c] = X[c].fillna(fills[c])
        return X

    @staticmethod
    def _engineer(X: pd.DataFrame) -> pd.DataFrame:
        r = X[RAIN_DAY_COLS].to_numpy(dtype=float)
        weights = API_DECAY ** np.arange(7)
        f = pd.DataFrame(index=X.index)
        f["rain_3d"] = r[:, :3].sum(axis=1)
        f["rain_antecedent_4_6"] = r[:, 4:].sum(axis=1)
        f["rain_api"] = (r * weights).sum(axis=1)
        f["rain_recent_share"] = f["rain_3d"] / (X["rain_total_7d"] + 1.0)
        f["rain_peak_ratio"] = X["rain_max_7d"] / (X["rain_mean_7d"] + 1.0)
        f["log_rain_total"] = np.log1p(X["rain_total_7d"].clip(lower=0))
        f["slope_x_rain"] = X["slope500"] * f["log_rain_total"]
        f["relief_x_rain"] = np.log1p(X["relief1km"].clip(lower=0)) * f["log_rain_total"]
        f["slope_local_minus_500"] = X["slope_degrees"] - X["slope500"]
        f["elev_point_minus_grid"] = X["elevation"] - X["elev"]
        f["relief_per_slope"] = X["relief1km"] / (X["slope500"] + 1.0)
        f["fines_frac"] = (X["clay"] + X["silt"]) / (X["clay"] + X["silt"] + X["sand"] + 1.0)
        f["clay_sand_ratio"] = X["clay"] / (X["sand"] + 1.0)
        f["lc_built"] = (X["landcover"] == 50).astype(float)
        f["lc_tree"] = (X["landcover"] == 10).astype(float)
        f["lc_bare_or_sparse"] = X["landcover"].isin([60, 70]).astype(float)
        f["lc_water_or_wetland"] = X["landcover"].isin([80, 90, 95]).astype(float)
        return f
