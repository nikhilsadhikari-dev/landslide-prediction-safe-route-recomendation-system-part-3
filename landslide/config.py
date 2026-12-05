"""Central configuration: paths, feature lists, and constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Data, model and outputs are not part of the repository; point to them with environment variables.
DATA_PATH = Path(os.environ.get("LANDSLIDE_DATA", ROOT / "data" / "final_dataset_with_features.csv"))
ARTIFACT_DIR = Path(os.environ.get("LANDSLIDE_ARTIFACTS", ROOT / "artifacts"))
REPORT_DIR = Path(os.environ.get("LANDSLIDE_REPORTS", ROOT / "reports"))

RANDOM_SEED = 42
N_FOLDS = 5
# Spatial block size (degrees) for spatial cross-validation. ~1 degree ≈ 111 km, far larger
# than the 5–20 km positive/negative pairing distance, so pairs and nearby events never
# leak across folds.
SPATIAL_BLOCK_DEG = 1.0

# ---------------------------------------------------------------------------
# Raw inputs the model consumes. These are exactly the physical quantities produced by the
# feature pipeline in github.com/nikhilsadhikari-dev/landslide-phase-1 (SRTM elevation, Horn
# slope, SoilGrids 0-5cm, GPM IMERG 7-day rainfall) plus the GEE terrain/landcover columns.
# ---------------------------------------------------------------------------
RAIN_DAY_COLS = [f"rain_day_{i}" for i in range(7)]
RAIN_AGG_COLS = ["rain_total_7d", "rain_mean_7d", "rain_max_7d", "rain_std_7d", "rainy_days_7d"]
SOIL_COLS = ["clay", "sand", "silt", "bdod", "cfvo"]
TERRAIN_COLS = ["elevation", "slope_degrees", "elev", "slope500", "relief1km"]
LANDCOVER_COL = "landcover"

RAW_FEATURES = TERRAIN_COLS + SOIL_COLS + RAIN_DAY_COLS + RAIN_AGG_COLS + [LANDCOVER_COL]
REQUIRED_INPUTS = ["latitude", "longitude"] + RAW_FEATURES

# ESA WorldCover classes present in the data (10 tree, 20 shrub, 30 grass, 40 crop, 50 built,
# 60 bare, 70 snow, 80 water, 90 wetland, 95 mangrove, 100 moss).
LANDCOVER_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]

# Columns that MUST NOT be used as features. They either (a) are copied from the source event
# onto its paired negative, so carry no signal and are unavailable at inference time, or
# (b) are only populated for one class / differ by data source and would leak the label.
LEAKY_OR_META_COLS = [
    "event_id", "label", "point_id", "event_date", "country_name", "country_code",
    "landslide_category", "landslide_trigger", "landslide_size", "landslide_setting",
    "gazeteer_closest_point", "gazeteer_distance", "negative_tier", "slide_frac",
    "static_source", "rain_source", "source_lat", "source_lon", "dist_from_source_km",
]

# Risk bands used by the API and router (on calibrated probability).
RISK_BANDS = [(0.0, "low"), (0.35, "moderate"), (0.55, "high"), (0.75, "very_high")]
