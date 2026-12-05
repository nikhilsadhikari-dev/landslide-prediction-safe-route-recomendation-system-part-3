"""Real-road route planner: geocode -> candidate road routes -> landslide risk per route -> safest.

Candidate routes come from OSRM (routing.openstreetmap.de, OpenStreetMap data, car/bike/foot):
  * OSRM's own alternatives, plus
  * detours forced through waypoints offset sideways from the straight line (±15 %, ±35 %), so that
    valleys/ridges the fastest route avoids are also evaluated.
Near-duplicate routes are merged. Every route is sampled every `sample_km` and scored with the
calibrated ensemble; routes are ranked by risk exposure (∫ risk · dl), then max risk, then time.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from .config import RAIN_DAY_COLS
from .hazard import nowcast, trigger_ratio
from .routing import HIGH_RISK, haversine_km

OSRM = "https://routing.openstreetmap.de/routed-{profile}/route/v1/driving/{coords}"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
UA = {"User-Agent": "landslide-risk-system/1.0"}
PROFILES = {"car": "car", "bike": "bike", "foot": "foot"}

_session = requests.Session()
_session.headers.update(UA)
_last_geocode = [0.0]


@lru_cache(maxsize=512)
def geocode(query: str, limit: int = 5, near: tuple[float, float] | None = None) -> list[dict]:
    """Place search via OpenStreetMap Nominatim (max 1 request/s per its usage policy).

    `near` biases results toward a box of about ±3° around a point (e.g. the other trip end),
    so ambiguous names resolve to the nearby place. Results are not restricted to the box.
    """
    wait = 1.0 - (time.time() - _last_geocode[0])
    if wait > 0:
        time.sleep(wait)
    _last_geocode[0] = time.time()
    params = {"q": query, "format": "jsonv2", "limit": limit}
    if near is not None:
        la, lo = near
        params |= {"viewbox": f"{lo - 3},{la + 3},{lo + 3},{la - 3}", "bounded": 0}
    r = _session.get(NOMINATIM, params=params, timeout=20)
    r.raise_for_status()
    return [{"name": x["display_name"], "lat": float(x["lat"]), "lon": float(x["lon"])} for x in r.json()]


def parse_place(value, near=None) -> tuple[float, float, str]:
    """Accept [lat, lon], "lat, lon" or a place name."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1]), f"{value[0]:.5f}, {value[1]:.5f}"
    s = str(value).strip()
    try:
        a, b = (float(x) for x in s.split(","))
        if -90 <= a <= 90 and -180 <= b <= 180:
            return a, b, s
    except ValueError:
        pass
    hits = geocode(s, near=near)
    if not hits:
        raise ValueError(f"place not found: {s!r}")
    return hits[0]["lat"], hits[0]["lon"], hits[0]["name"]


def _osrm(points: list[tuple[float, float]], profile: str, alternatives: bool) -> list[dict]:
    coords = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    url = OSRM.format(profile=PROFILES[profile], coords=coords)
    params = {"overview": "full", "geometries": "geojson", "alternatives": "3" if alternatives else "false"}
    r = _session.get(url, params=params, timeout=30)
    r.raise_for_status()
    j = r.json()
    if j.get("code") != "Ok":
        return []
    return [{"coords": rt["geometry"]["coordinates"], "distance_km": rt["distance"] / 1000,
             "duration_min": rt["duration"] / 60} for rt in j["routes"]]


def _via_points(a, b, fractions=(-0.35, -0.15, 0.15, 0.35)):
    (la1, lo1), (la2, lo2) = a, b
    kx = math.cos(math.radians((la1 + la2) / 2))
    dx, dy = (lo2 - lo1) * kx, (la2 - la1)
    mid = ((la1 + la2) / 2, (lo1 + lo2) / 2)
    return [(mid[0] + f * dx, mid[1] - f * dy / max(kx, 1e-6)) for f in fractions]  # perpendicular offsets


FALLBACK_SPEED_KMH = {"bike": 15.0, "foot": 4.5}


def _fetch_all(a, b, profile):
    jobs = [([a, b], True)] + [([a, v, b], False) for v in _via_points(a, b)]
    with ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(lambda j: _safe(lambda: _osrm(j[0], profile, j[1])), jobs))
    return [r for res in results for r in res]


def candidate_routes(a, b, profile="car", notes: list | None = None) -> list[dict]:
    routes = _fetch_all(a, b, profile)
    if not routes and profile in FALLBACK_SPEED_KMH:
        # The free bike/foot routers do not cover every region: fall back to the road network
        # from the car router and estimate travel time at a typical speed.
        routes = _fetch_all(a, b, "car")
        for r in routes:
            r["duration_min"] = r["distance_km"] / FALLBACK_SPEED_KMH[profile] * 60
        if routes and notes is not None:
            notes.append(f"No {profile} routing data for this region: showing road routes with travel time "
                         f"estimated at {FALLBACK_SPEED_KMH[profile]:g} km/h.")
    if not routes:
        raise ValueError("no road route found between these points")
    fastest = min(r["duration_min"] for r in routes)
    routes = [r for r in routes if r["duration_min"] <= 2.5 * fastest]  # drop absurd detours
    return _dedupe(routes)


def _safe(fn):
    try:
        return fn()
    except Exception:
        return []


def _dedupe(routes, tol_km=0.15, same=0.9):
    kept = []
    for r in sorted(routes, key=lambda r: r["duration_min"]):
        pts = np.array(r["coords"])[:: max(1, len(r["coords"]) // 150)]
        dup = False
        for k in kept:
            kp = np.array(k["coords"])[:: max(1, len(k["coords"]) // 400)]
            d = haversine_km(pts[:, 1][:, None], pts[:, 0][:, None], kp[:, 1][None, :], kp[:, 0][None, :]).min(1)
            if (d < tol_km).mean() >= same:
                dup = True
                break
        if not dup:
            kept.append(r)
    return kept


def _resample(coords, step_km):
    """Points every step_km along a polyline [[lon, lat], ...] plus cumulative distance."""
    c = np.asarray(coords, dtype=float)
    seg = haversine_km(c[:-1, 1], c[:-1, 0], c[1:, 1], c[1:, 0])
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(math.ceil(cum[-1] / step_km)) + 1)
    s = np.linspace(0, cum[-1], n)
    lon = np.interp(s, cum, c[:, 0])
    lat = np.interp(s, cum, c[:, 1])
    return lat, lon, s


def plan_routes(predictor, provider, origin, destination, profile="car", when=None, rain_mm=None,
                sample_km=0.5, max_points=4000, max_extra_pct=30.0,
                priority: str = "balanced") -> dict:
    """priority: "safest" (lowest risk, any time), "balanced" (safest within max_extra_pct of the
    fastest), or "fastest" (quickest route; its risk is still reported)."""
    if priority not in ("safest", "balanced", "fastest"):
        raise ValueError("priority must be 'safest', 'balanced' or 'fastest'")
    lat1, lon1, name1 = parse_place(origin)
    lat2, lon2, name2 = parse_place(destination, near=(round(lat1, 2), round(lon1, 2)))
    if haversine_km(lat1, lon1, lat2, lon2) > 800:
        raise ValueError("start and destination are more than 800 km apart; choose a shorter trip")
    notes: list[str] = []
    routes = candidate_routes((lat1, lon1), (lat2, lon2), profile, notes)

    total_km = sum(r["distance_km"] for r in routes)
    step = max(sample_km, total_km / max_points)
    samples = []
    for i, r in enumerate(routes):
        la, lo, s = _resample(r["coords"], step)
        samples.append(pd.DataFrame({"route": i, "latitude": la, "longitude": lo, "s_km": s}))
    pts = pd.concat(samples, ignore_index=True)
    feats = provider.get_features(pts[["latitude", "longitude"]], when, rain_mm)
    p = predictor.model.predict_proba(feats)[:, 1]
    pts["risk"] = p
    pts["ratio"] = [trigger_ratio(x) for x in feats.reindex(columns=RAIN_DAY_COLS).to_numpy(dtype=float)]
    pts["rain7"] = feats["rain_total_7d"].to_numpy(dtype=float)
    pts["elev_m"] = pd.to_numeric(feats.get("elevation"), errors="coerce").to_numpy(dtype=float)
    if "ref_distance_km" in feats:
        pts["ref_km"] = feats["ref_distance_km"].to_numpy()

    out = []
    for i, r in enumerate(routes):
        g = pts[pts.route == i]
        risk = g["risk"].to_numpy()
        seg_len = np.diff(g["s_km"].to_numpy())
        seg_risk = np.maximum(risk[:-1], risk[1:])  # conservative: worse end of each segment
        L = float(seg_len.sum()) or r["distance_km"]
        exposure = float((seg_len * seg_risk).sum())
        hotspots = g.loc[g["risk"] >= 0.75, ["latitude", "longitude", "risk"]]
        out.append({
            "id": i,
            "distance_km": round(r["distance_km"], 2),
            "duration_min": round(r["duration_min"], 1),
            "risk_exposure_km": round(exposure, 3),
            "mean_risk": round(exposure / L, 4),
            "max_risk": round(float(risk.max()), 4),
            "high_risk_km": round(float(seg_len[seg_risk >= HIGH_RISK].sum()), 2),
            "very_high_risk_km": round(float(seg_len[seg_risk >= 0.75].sum()), 2),
            "nowcast": _worst([nowcast(a, b) for a, b in zip(g["risk"], g["ratio"])]),
            "rain_7d_max_mm": None if g["rain7"].isna().all() else round(float(g["rain7"].max()), 1),
            "max_ref_distance_km": round(float(g["ref_km"].max()), 1) if "ref_km" in g else None,
            "geometry": r["coords"],
            "segments": [{"from": [float(a1), float(b1)], "to": [float(a2), float(b2)], "risk": round(float(rk), 3)}
                         for a1, b1, a2, b2, rk in zip(g.longitude.iloc[:-1], g.latitude.iloc[:-1],
                                                       g.longitude.iloc[1:], g.latitude.iloc[1:], seg_risk)],
            "hotspots": hotspots.round(5).head(25).to_dict("records"),
            "profile": _profile(g),
        })
    # Safety score 0-100 (higher = safer), relative to the riskiest candidate.
    ranked = sorted(out, key=lambda o: (_danger(o), o["duration_min"]))
    fastest = min(out, key=lambda o: o["duration_min"])
    for rank, o in enumerate(ranked, 1):
        o["rank"] = rank
        o["safety_score"] = round(100 * (1 - _danger(o)), 1)
        o["is_fastest"] = o is fastest
        o["extra_min_vs_fastest"] = round(o["duration_min"] - fastest["duration_min"], 1)
    budget = fastest["duration_min"] * (1 + max_extra_pct / 100)
    balanced = next(o for o in ranked if o["duration_min"] <= budget + 1e-9)
    recommended = {"safest": ranked[0], "fastest": fastest, "balanced": balanced}[priority]
    rain_known = rain_mm is not None or type(provider).__name__ != "ReferenceProvider"
    for o in ranked:
        o["within_time_budget"] = o["duration_min"] <= budget + 1e-9
        if not rain_known:
            o["nowcast"] = "no rainfall input"
    warnings = list(notes)
    far = [o["max_ref_distance_km"] for o in out if o["max_ref_distance_km"] is not None]
    if far and max(far) > 25:
        warnings.append(f"Parts of these routes are up to {max(far):.0f} km from the nearest surveyed site; "
                        "risk there is extrapolated. Use the 'online' data source for a better estimate.")
    return {"origin": {"name": name1, "lat": lat1, "lon": lon1},
            "destination": {"name": name2, "lat": lat2, "lon": lon2},
            "profile": profile, "routes": ranked, "safest_id": ranked[0]["id"], "fastest_id": fastest["id"],
            "recommended_id": recommended["id"], "balanced_id": balanced["id"], "priority": priority,
            "max_extra_pct": max_extra_pct,
            "rain_trigger_ratio_max": round(float(pts["ratio"].max()), 3) if rain_known else None, "warnings": warnings,
            "travel_date": (when or date.today()).isoformat(),
            "data_sources": {"terrain": str(feats.get("terrain_source", pd.Series(["surveyed sites (IDW)"])).iloc[0]),
                             "rain": "user scenario" if rain_mm is not None else
                                     str(feats.get("rain_source", pd.Series(["none"])).iloc[0])}}


def _profile(g: pd.DataFrame, n: int = 160) -> list[list[float]]:
    """Elevation profile [[distance_km, elevation_m, risk], ...] downsampled for the UI chart."""
    idx = np.unique(np.linspace(0, len(g) - 1, min(n, len(g))).astype(int))
    sub = g.iloc[idx]
    return [[round(float(d), 2), None if np.isnan(e) else round(float(e)), round(float(r), 3)]
            for d, e, r in zip(sub["s_km"], sub["elev_m"], sub["risk"])]


def _danger(o) -> float:
    """0 (safe) .. 1 (dangerous): mean risk, worst point, and share of the trip in high-risk terrain."""
    high_share = min(o["high_risk_km"] / max(o["distance_km"], 1e-6), 1.0)
    return 0.6 * o["mean_risk"] + 0.2 * o["max_risk"] + 0.2 * high_share


def _worst(levels):
    order = ["none", "advisory", "watch", "warning"]
    return max(levels, key=order.index) if levels else "none"
