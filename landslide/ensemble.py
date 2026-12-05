"""The production model object: features -> member models -> combiner -> calibrator -> risk band."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class LandslideEnsemble:
    feature_builder: object
    models: dict
    weights: dict | None
    stacker: object | None
    calibrator: object
    thresholds: dict
    risk_bands: list
    global_importance: dict = field(default_factory=dict)

    def member_probas(self, X: pd.DataFrame) -> pd.DataFrame:
        F = self.feature_builder.transform(X)
        return pd.DataFrame({n: m.predict_proba(F)[:, 1] for n, m in self.models.items()}, index=X.index)

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        P = self.member_probas(X)
        if self.stacker is not None:
            return self.stacker.predict_proba(_logit(P.to_numpy()))[:, 1]
        w = np.array([self.weights.get(n, 0.0) for n in P.columns])
        return P.to_numpy() @ (w / w.sum())

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability that a landslide occurs, shape (n, 2) like sklearn."""
        p = np.clip(self.calibrator.predict(self.predict_raw(X)), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def risk_band(self, p: float) -> str:
        band = self.risk_bands[0][1]
        for lo, name in self.risk_bands:
            if p >= lo:
                band = name
        return band

    def uncertainty(self, X: pd.DataFrame) -> np.ndarray:
        """Std-dev of member model probabilities: a cheap disagreement-based uncertainty signal."""
        return self.member_probas(X).std(axis=1).to_numpy()
