"""REST API:  uvicorn landslide.api:app --host 0.0.0.0 --port 8000

Docs at /docs. A map UI for risk + safe routes is served at /.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import date as Date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from . import __version__
from .config import REPORT_DIR
from .predictor import get_predictor
from .providers import ReferenceProvider
from .routing import SafeRouter, to_geojson

log = logging.getLogger("landslide.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Landslide Risk & Safe Route API", version=__version__,
              description="Calibrated landslide probability for a location + landslide-aware route recommendation.")


@lru_cache(maxsize=1)
def reference_provider():
    return ReferenceProvider()


@lru_cache(maxsize=1)
def live_provider():
    from .geodata import GeoDataProvider
    return GeoDataProvider()


def provider(name: str):
    """'live' (alias 'online'): free public geospatial data + weather forecast; 'reference': offline."""
    return live_provider() if name in ("live", "online") else reference_provider()


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    resp.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %s in %.1f ms", request.method, request.url.path, resp.status_code, ms)
    return resp


# ------------------------------------------------------------------------- schemas
class Rain(BaseModel):
    rain_mm: list[float] | None = Field(None, description="7 daily totals in mm; index 0 = target day, k = k days before")

    @field_validator("rain_mm")
    @classmethod
    def _seven(cls, v):
        if v is not None and (len(v) != 7 or any(x < 0 for x in v)):
            raise ValueError("rain_mm must be 7 non-negative daily totals")
        return v


class Features(BaseModel):
    """Raw physical inputs (same units as the landslide-phase-1 pipeline). Missing values are imputed."""
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    elevation: float | None = None
    slope_degrees: float | None = Field(None, ge=0, le=90)
    elev: float | None = None
    slope500: float | None = Field(None, ge=0, le=90)
    relief1km: float | None = Field(None, ge=0)
    clay: float | None = None
    sand: float | None = None
    silt: float | None = None
    bdod: float | None = None
    cfvo: float | None = None
    rain_day_0: float | None = None
    rain_day_1: float | None = None
    rain_day_2: float | None = None
    rain_day_3: float | None = None
    rain_day_4: float | None = None
    rain_day_5: float | None = None
    rain_day_6: float | None = None
    rain_total_7d: float | None = None
    rain_mean_7d: float | None = None
    rain_max_7d: float | None = None
    rain_std_7d: float | None = None
    rainy_days_7d: float | None = None
    landcover: float | None = None


class LocationQuery(Rain):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    date: Date | None = None
    provider: Literal["live", "reference", "online"] = "live"


class GridQuery(Rain):
    south: float = Field(..., ge=-90, le=90)
    west: float = Field(..., ge=-180, le=180)
    north: float = Field(..., ge=-90, le=90)
    east: float = Field(..., ge=-180, le=180)
    resolution_km: float = Field(1.0, gt=0.05, le=50)
    date: Date | None = None
    provider: Literal["live", "reference", "online"] = "live"

    @model_validator(mode="after")
    def _box(self):
        if self.south >= self.north or self.west >= self.east:
            raise ValueError("bbox must satisfy south < north and west < east")
        return self


class RouteQuery(Rain):
    start: tuple[float, float] = Field(..., description="(lat, lon)")
    end: tuple[float, float] = Field(..., description="(lat, lon)")
    mode: Literal["grid", "roads"] = "grid"
    roads_geojson: dict | None = None
    resolution_km: float = Field(1.0, gt=0.05, le=20)
    padding_km: float = Field(5.0, ge=0, le=100)
    block_threshold: float | None = Field(None, gt=0, le=1)
    max_detour: float = Field(1.5, ge=1.0, le=5.0)
    date: Date | None = None
    provider: Literal["live", "reference", "online"] = "live"
    geojson: bool = False

    @model_validator(mode="after")
    def _roads(self):
        if self.mode == "roads" and not self.roads_geojson:
            raise ValueError("mode='roads' requires roads_geojson")
        return self


# ------------------------------------------------------------------------- routes
@app.get("/health")
def health():
    p = get_predictor()
    return {"status": "ok", "model_version": p.version, "api_version": __version__}


@app.get("/model/info")
def model_info():
    p = get_predictor()
    metrics = json.loads((REPORT_DIR / "metrics.json").read_text()) if (REPORT_DIR / "metrics.json").exists() else {}
    return {"version": p.version, "trained_at": p.bundle.get("trained_at"), "combiner": p.bundle.get("combiner"),
            "calibration": p.bundle.get("calibration"), "members": list(p.model.models),
            "thresholds": p.thresholds, "risk_bands": p.model.risk_bands,
            "validation": metrics.get("validation"), "final_metrics": metrics.get("final"),
            "top_features": dict(list(p.model.global_importance.items())[:15])}


@app.post("/predict")
def predict(features: Features, explain: bool = True):
    return get_predictor().predict_one(features.model_dump(), explain=explain)


@app.post("/predict/batch")
def predict_batch(items: list[Features]):
    if not items or len(items) > 10000:
        raise HTTPException(422, "send between 1 and 10000 records")
    import pandas as pd
    out = get_predictor().predict_frame(pd.DataFrame([i.model_dump() for i in items]))
    return out.to_dict("records")


@app.post("/predict/location")
def predict_location(q: LocationQuery, explain: bool = True):
    import pandas as pd
    feats = provider(q.provider).get_features(pd.DataFrame([{"latitude": q.latitude, "longitude": q.longitude}]),
                                              q.date, q.rain_mm)
    rec = feats.iloc[0].to_dict()
    res = get_predictor().predict_one(rec, explain=explain)
    res["features_used"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}
    if rec.get("ref_distance_km", 0) > 25 and q.provider == "reference":
        res["warnings"].append(f"nearest reference point is {rec['ref_distance_km']} km away; "
                               "use provider='live' or supply features for a reliable estimate")
    return res


@app.post("/risk-grid")
def risk_grid(q: GridQuery):
    router = SafeRouter(get_predictor(), provider(q.provider))
    try:
        g = router.risk_grid(q.south, q.west, q.north, q.east, q.resolution_km, q.date, q.rain_mm)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"n_points": len(g), "points": g.drop(columns=["row", "col"]).round(5).to_dict("records")}


@app.post("/route")
def route(q: RouteQuery):
    router = SafeRouter(get_predictor(), provider(q.provider))
    try:
        res = router.route(q.start, q.end, mode=q.mode, roads_geojson=q.roads_geojson, when=q.date,
                           rain_mm=q.rain_mm, resolution_km=q.resolution_km, padding_km=q.padding_km,
                           block_threshold=q.block_threshold, max_detour=q.max_detour)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return to_geojson(res) if q.geojson else res


class PlanQuery(Rain):
    origin: str | list[float] = Field(..., description="place name, 'lat, lon', or [lat, lon]")
    destination: str | list[float]
    profile: Literal["car", "bike", "foot"] = "car"
    priority: Literal["safest", "balanced", "fastest"] = "balanced"
    max_extra_pct: float = Field(30.0, ge=0, le=300, description="balanced mode: max extra travel time (%) accepted for safety")
    date: Date | None = None
    provider: Literal["live", "reference", "online"] = "live"


    @field_validator("date")
    @classmethod
    def _forecast_horizon(cls, v):
        from datetime import date as _d, timedelta
        if v is not None and v > _d.today() + timedelta(days=15):
            raise ValueError("travel date must be at most 15 days ahead (limit of free weather forecasts)")
        return v


@app.get("/geocode")
def geocode_place(q: str, near_lat: float | None = None, near_lon: float | None = None):
    from .road_routes import geocode
    if len(q.strip()) < 3:
        return []
    try:
        near = (round(near_lat, 2), round(near_lon, 2)) if near_lat is not None and near_lon is not None else None
        return geocode(q.strip(), near=near)
    except Exception as e:
        raise HTTPException(502, f"geocoding service unavailable: {type(e).__name__}")


@app.post("/routes/plan")
def plan(q: PlanQuery):
    """Fetch every candidate road route between origin and destination, score landslide risk along
    each one, and rank them from safest to riskiest."""
    from .road_routes import plan_routes
    try:
        return plan_routes(get_predictor(), provider(q.provider), q.origin, q.destination, q.profile,
                           q.date, q.rain_mm, max_points=4000,
                           max_extra_pct=q.max_extra_pct, priority=q.priority)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # upstream routing/geocoding outage
        log.exception("route planning failed")
        raise HTTPException(502, f"route planning failed: {type(e).__name__}: {e}")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")
