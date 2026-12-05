"""Dataset loading, validation and spatial cross-validation folds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATA_PATH, N_FOLDS, RANDOM_SEED, REQUIRED_INPUTS, SPATIAL_BLOCK_DEG


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_INPUTS + ["label", "event_id"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df.drop_duplicates().reset_index(drop=True)
    df["event_date"] = pd.to_datetime(df["event_date"], format="mixed", errors="coerce")
    # Rows with no rainfall at all (pre-2000, before GPM IMERG) carry no trigger information.
    df = df[df["rain_source"].ne("none_pre_2000")].reset_index(drop=True)
    # Keep only complete positive/negative pairs so every event stays balanced.
    sizes = df.groupby("event_id")["label"].transform("nunique")
    return df[sizes == 2].reset_index(drop=True)


def spatial_groups(df: pd.DataFrame, block_deg: float = SPATIAL_BLOCK_DEG) -> np.ndarray:
    """Group id per row = spatial block of the event's *positive* location.

    Both members of an event pair get the same group, and all events in the same ~100 km
    block are held out together, so CV measures generalisation to unseen regions.
    """
    pos = df[df["label"] == 1].set_index("event_id")[["latitude", "longitude"]]
    lat = df["event_id"].map(pos["latitude"])
    lon = df["event_id"].map(pos["longitude"])
    by = np.floor((lat + 90) / block_deg).astype(int)
    bx = np.floor((lon + 180) / block_deg).astype(int)
    return (by * 100000 + bx).to_numpy()


def make_folds(df: pd.DataFrame, scheme: str = "spatial", n_folds: int = N_FOLDS, seed: int = RANDOM_SEED):
    """Return a list of (train_idx, test_idx).

    scheme="spatial": StratifiedGroupKFold over ~1° spatial blocks (primary, honest estimate).
    scheme="event":   StratifiedGroupKFold over event_id (pairs kept together, regions shared).
    """
    groups = spatial_groups(df) if scheme == "spatial" else df["event_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgkf.split(df, df["label"], groups))
