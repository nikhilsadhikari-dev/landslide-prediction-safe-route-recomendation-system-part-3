"""Unit + integration tests. Run:  python -m pytest -q tests"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from landslide.config import ARTIFACT_DIR, DATA_PATH, RAW_FEATURES
from landslide.data import load_dataset, make_folds, spatial_groups
from landslide.features import LandslideFeatureBuilder, clean_landcover
from landslide.providers import rain_features

HAS_MODEL = (ARTIFACT_DIR / "landslide_model.joblib").exists() and DATA_PATH.exists()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="run scripts/train.py first")


@pytest.fixture(scope="module")
def df():
    if not DATA_PATH.exists():
        pytest.skip("dataset not found; set LANDSLIDE_DATA")
    return load_dataset()


# ---------------------------------------------------------------- data / leakage
def test_dataset_is_balanced_pairs(df):
    assert (df.groupby("event_id")["label"].agg(["count", "sum"]) == [2, 1]).all().all()


def test_spatial_folds_never_split_an_event_or_block(df):
    g = spatial_groups(df)
    for tr, te in make_folds(df, "spatial"):
        assert not set(df.event_id.iloc[tr]) & set(df.event_id.iloc[te])
        assert not set(g[tr]) & set(g[te])


def test_landcover_float_artifact_removed():
    s = clean_landcover(pd.Series([10.000000000000002, 9.999999999, 50.0, 49.99, np.nan]))
    assert s.iloc[:4].tolist() == [10, 10, 50, 50] and np.isnan(s.iloc[4])


def test_feature_builder_outputs_no_nans_and_no_leaky_columns(df):
    fb = LandslideFeatureBuilder().fit(df)
    X = fb.transform(df)
    assert not X.isna().any().any()
    for leaky in ["static_source", "rain_source", "negative_tier", "slide_frac", "dist_from_source_km", "label"]:
        assert leaky not in X.columns


def test_soil_imputation_is_not_a_constant(df):
    """Median-fill would create a repeated constant that leaks the label; IDW must not."""
    fb = LandslideFeatureBuilder().fit(df)
    miss = df["clay"].isna()
    filled = fb.transform(df.loc[miss])["clay"]
    assert filled.nunique() > 0.5 * miss.sum()


def test_feature_builder_handles_minimal_input(df):
    fb = LandslideFeatureBuilder().fit(df)
    X = fb.transform(pd.DataFrame([{"latitude": 28.2, "longitude": 84.0}]))
    assert X.shape[0] == 1 and not X.isna().any().any()


def test_rain_features_match_pipeline_definition():
    f = rain_features(np.array([10, 0.5, 2, 0, 0, 0, 1.0]))
    assert f["rain_total_7d"] == pytest.approx(13.5)
    assert f["rainy_days_7d"] == 3 and f["rain_max_7d"] == 10


# ---------------------------------------------------------------- model
@needs_model
def test_predictor_outputs_valid_probabilities(df):
    from landslide.predictor import get_predictor
    p = get_predictor()
    out = p.predict_frame(df.sample(200, random_state=0)[["latitude", "longitude"] + RAW_FEATURES])
    assert out["probability"].between(0, 1).all()
    assert set(out["risk_band"]) <= {"low", "moderate", "high", "very_high"}


@needs_model
def test_predictor_ranks_steeper_terrain_higher():
    from landslide.predictor import get_predictor
    p = get_predictor()
    base = {"latitude": 27.7, "longitude": 85.3, "elevation": 1500, "elev": 1500, "slope500": 25,
            "relief1km": 600, "landcover": 10, **{f"rain_day_{i}": 20 for i in range(7)}}
    flat = p.predict_one({**base, "slope_degrees": 2}, explain=False)["probability"]
    steep = p.predict_one({**base, "slope_degrees": 40}, explain=False)["probability"]
    assert steep > flat


@needs_model
def test_explanations_present():
    from landslide.predictor import get_predictor
    r = get_predictor().predict_one({"latitude": 27.7, "longitude": 85.3, "slope_degrees": 30})
    assert len(r["top_factors"]) == 5 and "imputed" in " ".join(r["warnings"])


# ---------------------------------------------------------------- routing
@needs_model
def test_grid_route_is_no_riskier_than_shortest():
    from landslide.predictor import get_predictor
    from landslide.providers import ReferenceProvider
    from landslide.routing import SafeRouter
    r = SafeRouter(get_predictor(), ReferenceProvider()).route((-22.28, -42.53), (-22.15, -42.60), resolution_km=1.5)
    rec, sh = r["recommended"], r["shortest"]
    assert rec["risk_exposure_km"] <= sh["risk_exposure_km"] + 1e-9
    assert rec["length_km"] <= 1.5 * sh["length_km"] + 1e-9
    assert rec["coordinates"][0] != rec["coordinates"][-1]


@needs_model
def test_roads_mode_routes_around_high_risk_edge():
    from landslide.routing import SafeRouter

    class FakeModel:
        risk_bands = [(0.0, "low"), (0.55, "high")]
        def predict_proba(self, X):
            p = np.where(X["longitude"].between(0.009, 0.011) & (X["latitude"] < 0.001), 0.95, 0.05)
            return np.column_stack([1 - p, p])
        def risk_band(self, p):
            return "high" if p >= 0.55 else "low"

    class FakePred:
        model = FakeModel()

    class FakeProv:
        def get_features(self, pts, when=None, rain_mm=None):
            return pts.copy()

    # Direct road along the equator crosses a hazard; a detour goes north around it.
    roads = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [0.02, 0]]}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [0, 0.01], [0.02, 0.01], [0.02, 0]]}},
    ]}
    res = SafeRouter(FakePred(), FakeProv()).route((0, 0), (0, 0.02), mode="roads", roads_geojson=roads,
                                                   resolution_km=0.2, max_detour=3)
    assert res["shortest"]["max_risk"] >= 0.9
    assert res["recommended"]["max_risk"] < 0.1


# ---------------------------------------------------------------- API
@needs_model
def test_api_endpoints():
    from fastapi.testclient import TestClient
    from landslide.api import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"latitude": 27.7, "longitude": 85.3, "slope_degrees": 35, "slope500": 28})
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
    r = c.post("/predict/location", json={"latitude": -22.28, "longitude": -42.53, "provider": "reference",
                                           "rain_mm": [80, 60, 30, 10, 0, 0, 0]})
    assert r.status_code == 200
    assert c.post("/predict/location", json={"latitude": 1, "longitude": 1, "rain_mm": [1, 2]}).status_code == 422
    assert c.post("/predict", json={"latitude": 95, "longitude": 0}).status_code == 422
    r = c.post("/route", json={"start": [-22.28, -42.53], "end": [-22.15, -42.60], "resolution_km": 2, "geojson": True,
                                "provider": "reference"})
    assert r.status_code == 200 and r.json()["type"] == "FeatureCollection"
    assert c.get("/model/info").status_code == 200
    far = "2099-01-01"
    assert c.post("/routes/plan", json={"origin": "1,1", "destination": "1.1,1.1", "date": far}).status_code == 422


# ---------------------------------------------------------------- nowcast layer
def test_caine_threshold_and_nowcast():
    from landslide.hazard import caine_threshold_mm, nowcast, trigger_ratio
    assert caine_threshold_mm(1) == pytest.approx(102.7, abs=0.5)
    assert trigger_ratio([0] * 7) == 0
    assert trigger_ratio([150, 0, 0, 0, 0, 0, 0]) > 1
    assert nowcast(0.8, 1.2) == "warning" and nowcast(0.8, 0.1) == "none" and nowcast(0.2, 1.5) == "advisory"


# ---------------------------------------------------------------- road route planner (OSRM mocked)
@needs_model
def test_plan_routes_ranks_all_candidates(monkeypatch):
    from landslide import road_routes
    from landslide.predictor import get_predictor
    from landslide.providers import ReferenceProvider

    def fake_osrm(points, profile, alternatives):
        (la1, lo1), (la2, lo2) = points[0], points[-1]
        if alternatives:  # direct route + one bowed alternative
            return [{"coords": [[lo1, la1], [lo2, la2]], "distance_km": 20, "duration_min": 20},
                    {"coords": [[lo1, la1], [lo1 + 0.05, la1 + 0.08], [lo2, la2]], "distance_km": 24, "duration_min": 24}]
        mid = points[1]
        return [{"coords": [[lo1, la1], [mid[1], mid[0]], [lo2, la2]], "distance_km": 26, "duration_min": 27}]

    monkeypatch.setattr(road_routes, "_osrm", fake_osrm)
    res = road_routes.plan_routes(get_predictor(), ReferenceProvider(), [-22.28, -42.53], "-22.15, -42.60",
                                  max_extra_pct=30)
    routes = res["routes"]
    assert len(routes) >= 3
    assert [r["rank"] for r in routes] == list(range(1, len(routes) + 1))
    assert routes[0]["safety_score"] >= routes[-1]["safety_score"]
    rec = next(r for r in routes if r["id"] == res["recommended_id"])
    assert rec["within_time_budget"] and all(0 <= s["risk"] <= 1 for s in rec["segments"])
    assert rec["nowcast"] == "no rainfall input"

    fastest = road_routes.plan_routes(get_predictor(), ReferenceProvider(), [-22.28, -42.53], "-22.15, -42.60",
                                      priority="fastest")
    assert fastest["recommended_id"] == fastest["fastest_id"]
    safest = road_routes.plan_routes(get_predictor(), ReferenceProvider(), [-22.28, -42.53], "-22.15, -42.60",
                                     priority="safest")
    assert safest["recommended_id"] == safest["safest_id"] == safest["routes"][0]["id"]
    with pytest.raises(ValueError):
        road_routes.plan_routes(get_predictor(), ReferenceProvider(), [-22.28, -42.53], [-22.15, -42.60], priority="x")


def test_parse_place_accepts_coordinates_without_network():
    from landslide.road_routes import parse_place
    assert parse_place("-22.28, -42.53")[:2] == (-22.28, -42.53)
    assert parse_place([27.7, 85.3])[:2] == (27.7, 85.3)


# ---------------------------------------------------------------- live geodata (offline-safe parts)
def test_horn_slope_on_synthetic_plane():
    from landslide.geodata import GeoDataProvider
    z = np.add.outer(np.zeros(20), np.arange(20) * 90.0 * np.tan(np.radians(30)))  # 30° slope eastward, 90 m cells
    s = GeoDataProvider._horn(z, 1, 90.0, 90.0)
    assert s[10, 10] == pytest.approx(30, abs=0.01)
    assert GeoDataProvider._horn(z, 5, 90.0, 90.0)[10, 10] == pytest.approx(30, abs=0.01)


def test_bike_falls_back_to_car_network(monkeypatch):
    from landslide import road_routes

    def fake_osrm(points, profile, alternatives):
        if profile != "car":
            return []
        (la1, lo1), (la2, lo2) = points[0], points[-1]
        return [{"coords": [[lo1, la1], [lo2, la2]], "distance_km": 30.0, "duration_min": 25.0}]

    monkeypatch.setattr(road_routes, "_osrm", fake_osrm)
    notes = []
    routes = road_routes.candidate_routes((30.3, 78.0), (29.6, 79.7), "bike", notes)
    assert routes and routes[0]["duration_min"] == pytest.approx(120.0)  # 30 km at 15 km/h
    assert "No bike routing data" in notes[0]
