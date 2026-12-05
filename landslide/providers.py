"""Feature providers: turn (lat, lon[, date]) into the model's raw physical inputs.

* ReferenceProvider – offline. Interpolates terrain/soil/landcover from the training dataset's
  surveyed points (inverse-distance weighting). Good for demos, tests and areas with dense
  coverage; reports `ref_distance_km` so callers can see when it is extrapolating.
* OnlineProvider – live. Re-implements the landslide-phase-1 extraction recipe with free public
  APIs: OpenTopoData SRTM-90m (elevation, Horn slope), ISRIC SoilGrids 0–5 cm, and Open-Meteo
  daily precipitation (archive for past dates, forecast for today/future). Landcover falls
  back to the reference data because ESA WorldCover has no free point API.

Rainfall can always be overridden with a scenario (`rain_mm` = 7 values, day 0 = target day,
day k = k days before), which is how forecast or "what-if" storms are fed to the router.
"""
from __future__ import annotations

import math
import time
from datetime import date, timedelta
from typing import Iterable, Protocol

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

from .config import DATA_PATH, LANDCOVER_COL, RAIN_DAY_COLS, SOIL_COLS
from .features import clean_landcover

EARTH_R = 6371.0
STATIC_COLS = ["elevation", "slope_degrees", "elev", "slope500", "relief1km"] + SOIL_COLS


class FeatureProvider(Protocol):
    def get_features(self, points: pd.DataFrame, when: date | None = None,
                     rain_mm: Iterable[float] | None = None) -> pd.DataFrame: ...


def rain_features(days: np.ndarray) -> dict:
    """Same aggregates as imerg_rainfall_pipeline.compute_features (rainy day = >= 1 mm)."""
    d = np.asarray(days, dtype=float)
    v = d[~np.isnan(d)]
    out = {f"rain_day_{i}": d[i] for i in range(7)}
    if v.size == 0:
        return out | {k: np.nan for k in ["rain_total_7d", "rain_mean_7d", "rain_max_7d", "rain_std_7d"]} | {"rainy_days_7d": 0}
    return out | {"rain_total_7d": v.sum(), "rain_mean_7d": v.mean(), "rain_max_7d": v.max(),
                  "rain_std_7d": v.std() if v.size > 1 else 0.0, "rainy_days_7d": int((v >= 1.0).sum())}


def _apply_rain(out: pd.DataFrame, rain_mm) -> pd.DataFrame:
    if rain_mm is None:
        return out
    r = list(rain_mm)
    if len(r) != 7:
        raise ValueError("rain_mm must contain exactly 7 daily totals (day 0 = target day)")
    for k, v in rain_features(np.array(r, dtype=float)).items():
        out[k] = v
    return out


# ============================================================================ offline
class ReferenceProvider:
    def __init__(self, data_path=DATA_PATH, k: int = 6):
        df = pd.read_csv(data_path)
        df[LANDCOVER_COL] = clean_landcover(df[LANDCOVER_COL])
        self.ref = df.reset_index(drop=True)
        self.k = k
        self.tree = BallTree(np.radians(self.ref[["latitude", "longitude"]].to_numpy()), metric="haversine")

    def get_features(self, points, when=None, rain_mm=None):
        q = np.radians(points[["latitude", "longitude"]].to_numpy(dtype=float))
        dist, idx = self.tree.query(q, k=self.k)
        dist_km = dist * EARTH_R
        w = 1.0 / (dist_km + 0.5) ** 2
        out = pd.DataFrame({"latitude": points["latitude"].to_numpy(), "longitude": points["longitude"].to_numpy()})
        for c in STATIC_COLS + RAIN_DAY_COLS:
            vals = self.ref[c].to_numpy(dtype=float)[idx]
            m = ~np.isnan(vals)
            out[c] = np.where(m.any(1), (np.nan_to_num(vals) * w * m).sum(1) / np.maximum((w * m).sum(1), 1e-12), np.nan)
        out[LANDCOVER_COL] = self.ref[LANDCOVER_COL].to_numpy()[idx[:, 0]]
        agg = pd.DataFrame([rain_features(r) for r in out[RAIN_DAY_COLS].to_numpy()])
        out[agg.columns] = agg.to_numpy()
        out["ref_distance_km"] = dist_km[:, 0].round(2)
        return _apply_rain(out, rain_mm)


# ============================================================================ online
class OnlineProvider:
    OTD_URL = "https://api.opentopodata.org/v1/srtm90m"
    SOIL_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
    METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, fallback: ReferenceProvider | None = None, timeout: int = 30, fetch_soil: bool = True,
                 user_agent: str = "landslide-risk-system/1.0"):
        self.fallback = fallback or ReferenceProvider()
        self.timeout = timeout
        self.fetch_soil = fetch_soil
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent
        self._elev_cache: dict[tuple, float] = {}

    # ---------------------------------------------------------------- terrain
    def _elevations(self, pts: list[tuple[float, float]]) -> list[float]:
        todo = sorted({(round(a, 5), round(b, 5)) for a, b in pts} - self._elev_cache.keys())
        for i in range(0, len(todo), 100):  # OpenTopoData: 100 locations / request, 1 request / s
            chunk = todo[i:i + 100]
            r = self.s.get(self.OTD_URL, params={"locations": "|".join(f"{a},{b}" for a, b in chunk)},
                           timeout=self.timeout)
            r.raise_for_status()
            for (a, b), res in zip(chunk, r.json()["results"]):
                self._elev_cache[(a, b)] = res["elevation"] if res["elevation"] is not None else np.nan
            time.sleep(1.05)
        return [self._elev_cache[(round(a, 5), round(b, 5))] for a, b in pts]

    @staticmethod
    def _grid(lat, lon, spacing_m, n=3):
        dlat = spacing_m / 111320.0
        dlon = spacing_m / (111320.0 * max(math.cos(math.radians(lat)), 1e-6))
        h = n // 2
        return [(lat + dy * dlat, lon + dx * dlon) for dy in range(h, -h - 1, -1) for dx in range(-h, h + 1)]

    @staticmethod
    def _horn(z, cell):
        z1, z2, z3, z4, _, z6, z7, z8, z9 = z
        dzdx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8 * cell)
        dzdy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8 * cell)
        return math.degrees(math.atan(math.hypot(dzdx, dzdy)))

    def terrain(self, points: pd.DataFrame) -> pd.DataFrame:
        rows, req = [], []
        for lat, lon in points[["latitude", "longitude"]].to_numpy():
            g90, g500, g1k = self._grid(lat, lon, 90), self._grid(lat, lon, 500), self._grid(lat, lon, 500, n=5)
            rows.append((g90, g500, g1k))
            req += g90 + g500 + g1k
        self._elevations(req)
        out = []
        for g90, g500, g1k in rows:
            z90, z500, z1k = (self._elevations(g) for g in (g90, g500, g1k))
            out.append({"elevation": z90[4], "elev": float(np.nanmean(z500)),
                        "slope_degrees": self._horn(z90, 90.0), "slope500": self._horn(z500, 500.0),
                        "relief1km": float(np.nanmax(z1k) - np.nanmin(z1k))})
        return pd.DataFrame(out)

    # ------------------------------------------------------------------- soil
    def soil(self, lat, lon) -> dict:
        try:
            r = self.s.get(self.SOIL_URL, timeout=self.timeout, params=[
                ("lon", lon), ("lat", lat), *[("property", p) for p in SOIL_COLS], ("depth", "0-5cm"), ("value", "mean")])
            r.raise_for_status()
            out = {}
            for layer in r.json()["properties"]["layers"]:
                out[layer["name"]] = layer["depths"][0]["values"]["mean"]  # raw mapped units, as in d2.csv
            return out
        except Exception:
            return {}

    # ------------------------------------------------------------------- rain
    def rain(self, lat, lon, when: date) -> np.ndarray:
        start, end = when - timedelta(days=6), when
        recent = (date.today() - when).days < 5
        url = self.METEO_FORECAST if recent else self.METEO_ARCHIVE
        params = {"latitude": lat, "longitude": lon, "daily": "precipitation_sum", "timezone": "UTC",
                  "start_date": start.isoformat(), "end_date": end.isoformat()}
        r = self.s.get(url, params=params, timeout=self.timeout)
        r.raise_for_status()
        vals = r.json()["daily"]["precipitation_sum"]
        vals = [np.nan if v is None else float(v) for v in vals]
        return np.array(vals[::-1], dtype=float)  # day 0 = target day

    def get_features(self, points, when=None, rain_mm=None):
        when = when or date.today()
        base = self.fallback.get_features(points, when)  # landcover + safety net for any API failure
        try:
            t = self.terrain(points)
            for c in t.columns:
                base[c] = t[c].fillna(base[c]).to_numpy()
            base["terrain_source"] = "opentopodata_srtm90m"
        except Exception as e:  # pragma: no cover - network dependent
            base["terrain_source"] = f"reference_fallback ({type(e).__name__})"
        if self.fetch_soil:
            for i, (lat, lon) in enumerate(points[["latitude", "longitude"]].to_numpy()):
                for k, v in self.soil(lat, lon).items():
                    if v is not None:
                        base.loc[i, k] = v
        if rain_mm is None:
            for i, (lat, lon) in enumerate(points[["latitude", "longitude"]].to_numpy()):
                try:
                    for k, v in rain_features(self.rain(lat, lon, when)).items():
                        base.loc[i, k] = v
                except Exception:  # pragma: no cover
                    pass
        return _apply_rain(base, rain_mm)
