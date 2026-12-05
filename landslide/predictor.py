"""Production inference wrapper around the trained bundle."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ARTIFACT_DIR, RAIN_DAY_COLS, RAW_FEATURES
from .hazard import nowcast, trigger_ratio

MODEL_PATH = ARTIFACT_DIR / "landslide_model.joblib"

# Plausible physical ranges; values outside are flagged (not rejected) so callers can see
# when the model is extrapolating beyond its training distribution.
VALID_RANGES = {
    "latitude": (-90, 90), "longitude": (-180, 180), "elevation": (-450, 8850), "elev": (-450, 8850),
    "slope_degrees": (0, 90), "slope500": (0, 90), "relief1km": (0, 5000),
    "clay": (0, 1000), "sand": (0, 1000), "silt": (0, 1000), "bdod": (0, 300), "cfvo": (0, 1000),
    **{f"rain_day_{i}": (0, 2000) for i in range(7)}, "rain_total_7d": (0, 7000), "rainy_days_7d": (0, 7),
}


class LandslidePredictor:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        bundle = joblib.load(model_path)
        self.bundle = bundle
        self.model = bundle["model"]
        self.version = bundle.get("version", "unknown")
        self.thresholds = self.model.thresholds
        self._train_ranges = None

    # ------------------------------------------------------------------ core
    def predict_frame(self, df: pd.DataFrame, explain: bool = False, top_k: int = 5) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        p = self.model.predict_proba(df)[:, 1]
        rain = df.reindex(columns=RAIN_DAY_COLS).to_numpy(dtype=float)
        ratios = np.array([trigger_ratio(r) for r in rain])
        out = pd.DataFrame({
            "probability": np.round(p, 4),
            "risk_band": [self.model.risk_band(x) for x in p],
            "alert": p >= self.thresholds["safety"],
            "uncertainty": np.round(self.model.uncertainty(df), 4),
            "rain_trigger_ratio": np.round(ratios, 3),
            "nowcast": [nowcast(a, b) for a, b in zip(p, ratios)],
            "warnings": [self._warnings(r) for _, r in df.iterrows()],
        })
        if explain:
            out["top_factors"] = self.explain(df, top_k=top_k)
        return out

    def predict_one(self, record: dict, explain: bool = True) -> dict:
        row = self.predict_frame(pd.DataFrame([record]), explain=explain).iloc[0].to_dict()
        row["alert"] = bool(row["alert"])
        row["thresholds"] = self.thresholds
        row["model_version"] = self.version
        return row

    # ------------------------------------------------------------ explaining
    def explain(self, df: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
        """Per-prediction feature contributions (SHAP via LightGBM's native pred_contrib)."""
        lgbm = self.model.models.get("lightgbm")
        if lgbm is None:
            return [[] for _ in range(len(df))]
        F = self.model.feature_builder.transform(df)
        contrib = lgbm.booster_.predict(F, pred_contrib=True)
        names = list(F.columns)
        res = []
        for i in range(len(F)):
            c = contrib[i, :-1]
            order = np.argsort(-np.abs(c))[:top_k]
            res.append([{"feature": names[j], "value": round(float(F.iat[i, j]), 3),
                         "effect": "raises risk" if c[j] > 0 else "lowers risk",
                         "contribution": round(float(c[j]), 4)} for j in order])
        return res

    # ------------------------------------------------------------- validation
    @staticmethod
    def _warnings(row: pd.Series) -> list[str]:
        w = []
        for col, (lo, hi) in VALID_RANGES.items():
            v = row.get(col)
            if v is not None and pd.notna(v) and not (lo <= float(v) <= hi):
                w.append(f"{col}={v} outside plausible range [{lo}, {hi}]")
        missing = [c for c in RAW_FEATURES if c not in row or pd.isna(row.get(c))]
        if missing:
            w.append(f"imputed: {', '.join(missing)}")
        return w


@lru_cache(maxsize=1)
def get_predictor(model_path: str | None = None) -> LandslidePredictor:
    return LandslidePredictor(model_path or MODEL_PATH)
