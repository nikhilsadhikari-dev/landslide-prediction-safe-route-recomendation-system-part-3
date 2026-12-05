"""Safe-route recommendation on top of the landslide risk model.

Two network modes:
  * grid  – an 8-connected lattice over the area between start and end (off-road / planning view)
  * roads – a user-supplied GeoJSON road network (LineStrings, e.g. exported from OpenStreetMap)

Each edge carries a length and a landslide risk (the max calibrated probability sampled along
it — conservative). Routes are found with Dijkstra on

    cost = length_km * (1 + risk_weight * risk)            (risk_weight = 0 -> plain shortest)

with optional hard avoidance of edges whose risk >= block_threshold. Sweeping risk_weight
yields a set of Pareto options (shorter-but-riskier ... longer-but-safer); the recommendation is
the option with the lowest exposure whose detour stays within `max_detour` of the shortest.
"""
from __future__ import annotations

import math
from datetime import date

import networkx as nx
import numpy as np
import pandas as pd

from .hazard import nowcast, trigger_ratio
from .predictor import LandslidePredictor
from .config import RAIN_DAY_COLS
from .providers import FeatureProvider

EARTH_R = 6371.0
HIGH_RISK = 0.55


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


class SafeRouter:
    def __init__(self, predictor: LandslidePredictor, provider: FeatureProvider, max_points: int = 6000):
        self.predictor = predictor
        self.provider = provider
        self.max_points = max_points

    # ------------------------------------------------------------------ risk
    def score_points(self, pts: pd.DataFrame, when: date | None = None, rain_mm=None) -> pd.DataFrame:
        if len(pts) > self.max_points:
            raise ValueError(f"{len(pts)} sample points exceeds max_points={self.max_points}; "
                             "increase resolution_km or shrink the area")
        feats = self.provider.get_features(pts.reset_index(drop=True), when, rain_mm)
        p = self.predictor.model.predict_proba(feats)[:, 1]
        out = pts.reset_index(drop=True).copy()
        out["probability"] = p
        out["risk_band"] = [self.predictor.model.risk_band(x) for x in p]
        out["rain_trigger_ratio"] = [trigger_ratio(r) for r in feats.reindex(columns=RAIN_DAY_COLS).to_numpy(dtype=float)]
        out["nowcast"] = [nowcast(a, b) for a, b in zip(p, out["rain_trigger_ratio"])]
        if "ref_distance_km" in feats:
            out["ref_distance_km"] = feats["ref_distance_km"].to_numpy()
        return out

    def risk_grid(self, south, west, north, east, resolution_km=1.0, when=None, rain_mm=None) -> pd.DataFrame:
        mid = math.radians((south + north) / 2)
        dlat = resolution_km / 111.32
        dlon = resolution_km / (111.32 * max(math.cos(mid), 1e-6))
        lats = np.arange(south, north + dlat / 2, dlat)
        lons = np.arange(west, east + dlon / 2, dlon)
        LA, LO = np.meshgrid(lats, lons, indexing="ij")
        pts = pd.DataFrame({"latitude": LA.ravel(), "longitude": LO.ravel(),
                            "row": np.repeat(np.arange(len(lats)), len(lons)),
                            "col": np.tile(np.arange(len(lons)), len(lats))})
        return self.score_points(pts, when, rain_mm)

    # --------------------------------------------------------------- graphs
    def _grid_graph(self, start, end, resolution_km, padding_km, when, rain_mm):
        pad_lat = padding_km / 111.32
        pad_lon = padding_km / (111.32 * max(math.cos(math.radians((start[0] + end[0]) / 2)), 1e-6))
        grid = self.risk_grid(min(start[0], end[0]) - pad_lat, min(start[1], end[1]) - pad_lon,
                              max(start[0], end[0]) + pad_lat, max(start[1], end[1]) + pad_lon,
                              resolution_km, when, rain_mm)
        G = nx.Graph()
        key = {(r, c): i for i, (r, c) in enumerate(zip(grid["row"], grid["col"]))}
        for i, r in grid.iterrows():
            G.add_node(i, lat=r.latitude, lon=r.longitude, risk=r.probability)
        for (r, c), i in key.items():
            for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                j = key.get((r + dr, c + dc))
                if j is not None:
                    self._add_edge(G, i, j, [G.nodes[i]["risk"], G.nodes[j]["risk"]])
        return G, grid

    def _roads_graph(self, roads_geojson: dict, resolution_km, when, rain_mm):
        segments, samples = [], []
        for feat in roads_geojson.get("features", []):
            geom = feat.get("geometry") or {}
            lines = [geom["coordinates"]] if geom.get("type") == "LineString" else (
                geom["coordinates"] if geom.get("type") == "MultiLineString" else [])
            for line in lines:
                for (lon1, lat1, *_), (lon2, lat2, *_) in zip(line[:-1], line[1:]):
                    n = max(1, int(math.ceil(haversine_km(lat1, lon1, lat2, lon2) / resolution_km)))
                    ts = np.linspace(0, 1, n + 1)
                    idx = list(range(len(samples), len(samples) + len(ts)))
                    samples += [(lat1 + t * (lat2 - lat1), lon1 + t * (lon2 - lon1)) for t in ts]
                    segments.append(((round(lat1, 6), round(lon1, 6)), (round(lat2, 6), round(lon2, 6)), idx))
        if not segments:
            raise ValueError("roads GeoJSON contains no LineString geometry")
        pts = pd.DataFrame(samples, columns=["latitude", "longitude"]).drop_duplicates().reset_index()
        scored = self.score_points(pts[["latitude", "longitude"]], when, rain_mm)
        lookup = dict(zip(zip(scored.latitude.round(7), scored.longitude.round(7)), scored.probability))
        G = nx.Graph()
        for a, b, idx in segments:
            risks = [lookup[(round(samples[k][0], 7), round(samples[k][1], 7))] for k in idx]
            for node, r in ((a, risks[0]), (b, risks[-1])):
                if node not in G:
                    G.add_node(node, lat=node[0], lon=node[1], risk=r)
            self._add_edge(G, a, b, risks)
        return G, scored

    @staticmethod
    def _add_edge(G, u, v, risks):
        nu, nv = G.nodes[u], G.nodes[v]
        length = float(haversine_km(nu["lat"], nu["lon"], nv["lat"], nv["lon"]))
        risk = float(np.max(risks))
        if G.has_edge(u, v) and G[u][v]["length"] <= length:
            return
        G.add_edge(u, v, length=length, risk=risk)

    @staticmethod
    def _nearest(G, lat, lon):
        nodes = list(G.nodes)
        la = np.array([G.nodes[n]["lat"] for n in nodes])
        lo = np.array([G.nodes[n]["lon"] for n in nodes])
        d = haversine_km(lat, lon, la, lo)
        k = int(np.argmin(d))
        return nodes[k], float(d[k])

    # --------------------------------------------------------------- routing
    @staticmethod
    def _summarise(G, path, label, risk_weight):
        L = R = H = 0.0
        mx = 0.0
        for u, v in zip(path[:-1], path[1:]):
            e = G[u][v]
            L += e["length"]
            R += e["length"] * e["risk"]
            H += e["length"] if e["risk"] >= HIGH_RISK else 0.0
            mx = max(mx, e["risk"])
        return {"label": label, "risk_weight": risk_weight, "length_km": round(L, 3),
                "risk_exposure_km": round(R, 3), "mean_risk": round(R / L, 4) if L else 0.0,
                "max_risk": round(mx, 4), "high_risk_km": round(H, 3),
                "coordinates": [[G.nodes[n]["lon"], G.nodes[n]["lat"]] for n in path]}

    def route(self, start, end, *, mode="grid", roads_geojson=None, when=None, rain_mm=None,
              resolution_km=1.0, padding_km=5.0, block_threshold=None, max_detour=1.5,
              risk_weights=(0.0, 1.0, 3.0, 8.0, 20.0, 50.0)) -> dict:
        if mode == "roads":
            G, scored = self._roads_graph(roads_geojson, resolution_km, when, rain_mm)
        else:
            G, scored = self._grid_graph(start, end, resolution_km, padding_km, when, rain_mm)
        s, ds = self._nearest(G, *start)
        t, dt = self._nearest(G, *end)

        H = G
        if block_threshold is not None:
            H = G.edge_subgraph([(u, v) for u, v, e in G.edges(data=True) if e["risk"] < block_threshold]).copy()
            if s not in H or t not in H or not nx.has_path(H, s, t):
                H = None
        options, seen = [], set()
        for w in risk_weights:
            graph = H if H is not None else G
            try:
                path = nx.dijkstra_path(graph, s, t, weight=lambda u, v, e, w=w: e["length"] * (1 + w * e["risk"]))
            except nx.NetworkXNoPath:
                continue
            sig = tuple(path)
            if sig in seen:
                continue
            seen.add(sig)
            options.append(self._summarise(G, path, "shortest" if w == 0 else f"risk_weight_{w:g}", w))
        if not options:
            raise ValueError("start and end are not connected in the network")
        shortest = min(options, key=lambda o: o["length_km"])
        within = [o for o in options if o["length_km"] <= max_detour * shortest["length_km"] + 1e-9]
        best = min(within, key=lambda o: (o["risk_exposure_km"], o["max_risk"], o["length_km"]))
        best = {**best, "label": "recommended"}
        return {
            "recommended": best,
            "shortest": shortest,
            "options": options,
            "blocked_threshold_applied": block_threshold is not None and H is not None,
            "snap_distance_km": {"start": round(ds, 3), "end": round(dt, 3)},
            "risk_reduction_vs_shortest": {
                "exposure_pct": round(100 * (1 - best["risk_exposure_km"] / shortest["risk_exposure_km"]), 1)
                if shortest["risk_exposure_km"] else 0.0,
                "extra_km": round(best["length_km"] - shortest["length_km"], 3),
            },
            "rain_trigger_ratio_max": round(float(scored["rain_trigger_ratio"].max()), 3),
            "nowcast_counts": scored["nowcast"].value_counts().to_dict(),
            "risk_points": scored[["latitude", "longitude", "probability", "risk_band", "nowcast"]].round(5).to_dict("records"),
        }


def to_geojson(result: dict) -> dict:
    feats = []
    for o in [result["recommended"], *result["options"]]:
        props = {k: v for k, v in o.items() if k != "coordinates"}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "LineString", "coordinates": o["coordinates"]}})
    for p in result["risk_points"]:
        feats.append({"type": "Feature", "properties": {"probability": p["probability"], "risk_band": p["risk_band"]},
                      "geometry": {"type": "Point", "coordinates": [p["longitude"], p["latitude"]]}})
    return {"type": "FeatureCollection", "features": feats}
