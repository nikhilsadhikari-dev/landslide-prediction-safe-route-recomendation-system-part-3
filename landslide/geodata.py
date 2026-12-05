"""Live features from free, key-less geospatial platforms (works anywhere on Earth).

| feature                                   | source (free, no account)                                        |
|-------------------------------------------|------------------------------------------------------------------|
| elevation, slope_degrees, elev, slope500, | Copernicus DEM GLO-90 — Cloud-Optimised GeoTIFFs, AWS Open Data   |
|   relief1km                               |   https://registry.opendata.aws/copernicus-dem/                  |
| landcover                                 | ESA WorldCover 2021 v200, 10 m — AWS Open Data                   |
|                                           |   https://registry.opendata.aws/esa-worldcover-vito/             |
| clay, sand, silt, bdod, cfvo (0–5 cm)     | ISRIC SoilGrids 2.0, 1 km aggregated GeoTIFFs (files.isric.org)  |
| rain_day_0..6 (+ aggregates)              | Open-Meteo: forecast API (up to 16 days ahead / 92 days back),   |
|                                           |   ERA5 archive API for older dates                               |

Rasters are read once per area (window covering all requested points), not per point, so a
whole route of thousands of samples is scored in seconds. Tiles are cached in memory.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
from scipy import ndimage

from .config import SOIL_COLS
from .providers import rain_features

DEM_URL = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif"
SOIL_URL = "https://files.isric.org/soilgrids/latest/data_aggregated/1000m/{p}/{p}_0-5cm_mean_1000.tif"
METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_CACHEMAX=512,
                VSI_CACHE=True, GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_RETRY_DELAY=1)
M_PER_DEG = 111320.0
# Median ratios training/live from the calibration run (live GLO-90 slopes are systematically lower).
SLOPE_POINT_SCALE = 1 / 0.792
SLOPE500_SCALE = 1 / 0.745


def _tile_name(lat_floor: int, lon_floor: int):
    return dict(ns="N" if lat_floor >= 0 else "S", lat=abs(lat_floor), ew="E" if lon_floor >= 0 else "W", lon=abs(lon_floor))


class _LRU:
    def __init__(self, n):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get(self, k, make):
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        v = make()
        with self.lock:
            self.d[k] = v
            while len(self.d) > self.n:
                self.d.popitem(last=False)
        return v


class GeoDataProvider:
    """FeatureProvider backed by public cloud-optimised rasters + Open-Meteo."""

    name = "live"

    def __init__(self, timeout: int = 30, user_agent: str = "landslide-risk-system/1.0"):
        import rasterio  # noqa: F401  (fail fast if missing)
        self.timeout = timeout
        self.http = requests.Session()
        self.http.headers["User-Agent"] = user_agent
        self._dem = _LRU(24)
        self._wc = _LRU(6)
        self._soil = _LRU(40)

    # ------------------------------------------------------------------ DEM
    def _dem_tile(self, la: int, lo: int):
        """Elevation array for the 1°x1° tile with SW corner (la, lo); None over open ocean."""
        def load():
            import rasterio
            try:
                with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + DEM_URL.format(**_tile_name(la, lo))) as ds:
                    return ds.read(1).astype("float32")
            except Exception:
                return None
        return self._dem.get((la, lo), load)

    def _dem_mosaic(self, s, w, n, e):
        """Mosaic of the 90 m DEM covering [s, n] x [w, e] (degree bounds), with geotransform."""
        la0, la1, lo0, lo1 = math.floor(s), math.floor(n), math.floor(w), math.floor(e)
        rows = []
        for la in range(la1, la0 - 1, -1):           # north to south
            row = []
            for lo in range(lo0, lo1 + 1):
                t = self._dem_tile(la, lo)
                if t is None:
                    t = np.zeros((1200, 1200), "float32")
                elif t.shape[1] != 1200:             # high-latitude tiles are narrower in longitude
                    t = ndimage.zoom(t, (1, 1200 / t.shape[1]), order=1)
                row.append(t)
            rows.append(np.hstack(row))
        z = np.vstack(rows)
        return z, (lo0, la1 + 1, 1 / 1200)            # origin lon, origin lat (top), pixel size (deg)

    @staticmethod
    def _horn(z, k, dx, dy):
        """Horn slope (degrees) using neighbours k pixels away (k=1 → native 90 m; k≈6 → ~500 m)."""
        p = np.pad(z, k, mode="edge")
        c = lambda di, dj: p[k + di:k + di + z.shape[0], k + dj:k + dj + z.shape[1]]
        z1, z2, z3 = c(-k, -k), c(-k, 0), c(-k, k)
        z4, z6 = c(0, -k), c(0, k)
        z7, z8, z9 = c(k, -k), c(k, 0), c(k, k)
        gx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8 * k * dx)
        gy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8 * k * dy)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    def terrain(self, lat, lon) -> pd.DataFrame:
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = pd.DataFrame(index=range(len(lat)), columns=["elevation", "slope_degrees", "elev", "slope500", "relief1km"],
                           dtype=float)
        # Process each 1° cluster with a 0.03° (~3 km) halo so neighbourhood filters see real terrain.
        keys = list(zip(np.floor(lat).astype(int), np.floor(lon).astype(int)))
        for key in sorted(set(keys)):
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            s, n = lat[idx].min() - 0.03, lat[idx].max() + 0.03
            w, e = lon[idx].min() - 0.03, lon[idx].max() + 0.03
            z, (ox, oy, px) = self._dem_mosaic(s, w, n, e)
            # crop to the halo window to keep filters fast
            r0, r1 = int((oy - n) / px), int(math.ceil((oy - s) / px))
            c0, c1 = int((w - ox) / px), int(math.ceil((e - ox) / px))
            r0, c0 = max(r0, 0), max(c0, 0)
            z = z[r0:r1, c0:c1]
            top, left = oy - r0 * px, ox + c0 * px
            midlat = math.radians((s + n) / 2)
            dy = px * M_PER_DEG
            dx = px * M_PER_DEG * max(math.cos(midlat), 1e-6)
            # Definitions calibrated against the training data's GEE-derived values
            # (scripts/validate_live_features.py, 300 points; reports/live_feature_candidates.csv):
            #   slope_degrees ~ 90 m Horn slope at the point, de-biased (GLO-90 is smoother)  corr 0.79
            #   slope500      ~ mean 90 m slope over a ~1 km box, de-biased                    corr 0.97
            #   elev          ~ mean elevation over a ~1 km box                                MAE 4.8 m
            #   relief1km     ~ max - min elevation within a 1 km radius                       corr 0.996
            slope90 = self._horn(z, 1, dx, dy)
            k1km = max(1, round(1000 / dy))
            slope500 = np.minimum(ndimage.uniform_filter(slope90, size=k1km) * SLOPE500_SCALE, 89.0)
            slope90 = np.minimum(slope90 * SLOPE_POINT_SCALE, 89.0)
            elev500 = ndimage.uniform_filter(z, size=k1km)
            r = max(1, round(1000 / dy))
            fp = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r          # 1 km radius disc
            relief = ndimage.maximum_filter(z, footprint=fp) - ndimage.minimum_filter(z, footprint=fp)
            fr = (top - lat[idx]) / px - 0.5
            fc = (lon[idx] - left) / px - 0.5
            coords = np.vstack([fr, fc])
            out.loc[idx, "elevation"] = ndimage.map_coordinates(z, coords, order=1, mode="nearest")
            ri, ci = np.clip(np.round(fr).astype(int), 0, z.shape[0] - 1), np.clip(np.round(fc).astype(int), 0, z.shape[1] - 1)
            out.loc[idx, "slope_degrees"] = slope90[ri, ci]
            out.loc[idx, "elev"] = elev500[ri, ci]
            out.loc[idx, "slope500"] = slope500[ri, ci]
            out.loc[idx, "relief1km"] = relief[ri, ci]
        return out

    # ------------------------------------------------------------ landcover
    def landcover(self, lat, lon) -> np.ndarray:
        import rasterio
        from rasterio.windows import from_bounds
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = np.full(len(lat), np.nan)
        keys = list(zip((np.floor(lat / 3) * 3).astype(int), (np.floor(lon / 3) * 3).astype(int)))
        for key in sorted(set(keys)):
            idx = np.array([i for i, k in enumerate(keys) if k == key])
            s, n = lat[idx].min() - 0.001, lat[idx].max() + 0.001
            w, e = lon[idx].min() - 0.001, lon[idx].max() + 0.001
            try:
                with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + WC_URL.format(**_tile_name(*key))) as ds:
                    win = from_bounds(w, s, e, n, ds.transform).round_offsets().round_lengths()
                    # Native 10 m for local areas; for long trips decimate to the COG overview that keeps
                    # the window <= ~1500 px a side (~80-160 m: fast, still road-scale).
                    f = 1
                    while max(win.height, win.width) / f > 1500 and f < 64:
                        f *= 2
                    shape = (max(1, int(win.height // f)), max(1, int(win.width // f)))
                    arr = ds.read(1, window=win, out_shape=shape, resampling=rasterio.enums.Resampling.nearest,
                                  boundless=True, fill_value=80)
                fr = ((n - lat[idx]) / (n - s) * shape[0]).astype(int).clip(0, shape[0] - 1)
                fc = ((lon[idx] - w) / (e - w) * shape[1]).astype(int).clip(0, shape[1] - 1)
                out[idx] = arr[fr, fc]
            except Exception:
                out[idx] = 80  # no WorldCover tile => open water
        out[out == 0] = 80
        return out

    # ----------------------------------------------------------------- soil
    def soil(self, lat, lon) -> pd.DataFrame:
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)

        def one(prop):
            import rasterio
            from rasterio.warp import transform
            from rasterio.windows import from_bounds
            res = np.full(len(lat), np.nan)
            with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + SOIL_URL.format(p=prop)) as ds:
                xs_all, ys_all = transform("EPSG:4326", ds.crs, lon.tolist(), lat.tolist())
                xs_all, ys_all = np.array(xs_all), np.array(ys_all)
                # One small window per 2° cluster (never one window spanning distant points).
                keys = list(zip(np.floor(lat / 2).astype(int), np.floor(lon / 2).astype(int)))
                for key in sorted(set(keys)):
                    idx = np.array([i for i, k in enumerate(keys) if k == key])
                    xs, ys = xs_all[idx], ys_all[idx]
                    pad = 15000  # 15 km halo to find valid soil next to urban/water masks
                    win = from_bounds(xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad, ds.transform)
                    win = win.round_offsets().round_lengths()
                    arr = ds.read(1, window=win, boundless=True, fill_value=ds.nodata).astype("float32")
                    tr = ds.window_transform(win)
                    bad = (arr == ds.nodata) | (arr <= 0)
                    if bad.all():
                        continue
                    if bad.any():  # nearest valid pixel
                        ii = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
                        arr = arr[tuple(ii)]
                    c = ((xs - tr.c) / tr.a).astype(int).clip(0, arr.shape[1] - 1)
                    r = ((ys - tr.f) / tr.e).astype(int).clip(0, arr.shape[0] - 1)
                    res[idx] = arr[r, c]
            return res

        with ThreadPoolExecutor(max_workers=5) as ex:
            vals = dict(zip(SOIL_COLS, ex.map(lambda p: _try(lambda: one(p), np.full(len(lat), np.nan)), SOIL_COLS)))
        return pd.DataFrame(vals)

    # ----------------------------------------------------------------- rain
    def rain(self, lat, lon, when: date) -> np.ndarray:
        """(n, 7) daily precipitation, column 0 = `when`, column k = k days before.

        Uses the Open-Meteo forecast API (which blends weather models and covers 92 days back to
        16 days ahead) and the ERA5 archive for older dates. Points are snapped to a 0.1° grid
        (the models' native resolution) so a long route needs only a handful of requests.
        """
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        today = date.today()
        if when > today + timedelta(days=15):
            raise ValueError("rainfall forecast is only available up to 15 days ahead")
        url = METEO_FORECAST if (today - when).days <= 85 else METEO_ARCHIVE
        g = pd.DataFrame({"la": np.round(lat, 1), "lo": np.round(lon, 1)})
        cells = g.drop_duplicates().reset_index(drop=True)
        series = {}
        for i in range(0, len(cells), 50):
            chunk = cells.iloc[i:i + 50]
            r = self.http.get(url, timeout=self.timeout, params={
                "latitude": ",".join(f"{v:.1f}" for v in chunk.la), "longitude": ",".join(f"{v:.1f}" for v in chunk.lo),
                "daily": "precipitation_sum", "timezone": "UTC",
                "start_date": (when - timedelta(days=6)).isoformat(), "end_date": when.isoformat()})
            r.raise_for_status()
            js = r.json()
            js = js if isinstance(js, list) else [js]
            for (la, lo), j in zip(zip(chunk.la, chunk.lo), js):
                v = [np.nan if x is None else float(x) for x in j["daily"]["precipitation_sum"]]
                series[(la, lo)] = np.array(v[::-1])
        return np.vstack([series[(a, b)] for a, b in zip(g.la, g.lo)])

    # ------------------------------------------------------------- provider
    def get_features(self, points: pd.DataFrame, when: date | None = None, rain_mm=None) -> pd.DataFrame:
        when = when or date.today()
        lat, lon = points["latitude"].to_numpy(float), points["longitude"].to_numpy(float)
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_ter = ex.submit(self.terrain, lat, lon)
            f_lc = ex.submit(self.landcover, lat, lon)
            f_soil = ex.submit(self.soil, lat, lon)
            f_rain = None if rain_mm is not None else ex.submit(self.rain, lat, lon, when)
            out = pd.concat([pd.DataFrame({"latitude": lat, "longitude": lon}), f_ter.result(), f_soil.result()], axis=1)
            out["landcover"] = f_lc.result()
            if f_rain is not None:
                try:
                    R = f_rain.result()
                    rain_src = "open-meteo forecast" if when >= date.today() - timedelta(days=1) else "open-meteo observed/reanalysis"
                except Exception as exc:  # weather API down: model imputes rain, nowcast becomes unknown
                    R, rain_src = np.full((len(lat), 7), np.nan), f"unavailable ({type(exc).__name__})"
            else:
                R, rain_src = np.tile(np.asarray(rain_mm, float), (len(lat), 1)), "user scenario"
        agg = pd.DataFrame([rain_features(r) for r in R])
        out[agg.columns] = agg.to_numpy()
        out["rain_source"] = rain_src
        out["terrain_source"] = "copernicus-dem-glo90"
        return out


def _try(fn, default):
    try:
        return fn()
    except Exception:
        return default
