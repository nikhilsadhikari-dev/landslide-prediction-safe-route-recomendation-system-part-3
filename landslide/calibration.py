"""Probability calibrators (importable so pickled bundles load outside the training script)."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


class IdentityCalibrator:
    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, dtype=float)


class IsotonicCalibrator:
    def fit(self, p, y):
        self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(p, y)
        return self

    def predict(self, p):
        return self.model_.predict(np.asarray(p, dtype=float))


class BetaCalibrator:
    """Beta calibration (Kull et al., 2017): logistic on [ln p, -ln(1-p)].

    With platt=True it degrades to Platt scaling on the logit.
    """

    def __init__(self, platt: bool = False):
        self.platt = platt

    def _design(self, p):
        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        if self.platt:
            return np.log(p / (1 - p))[:, None]
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, p, y):
        self.model_ = LogisticRegression(C=1e4, max_iter=1000).fit(self._design(p), y)
        return self

    def predict(self, p):
        return self.model_.predict_proba(self._design(p))[:, 1]


def fit_calibrator(kind: str, p, y):
    return {"none": IdentityCalibrator, "isotonic": IsotonicCalibrator,
            "beta": BetaCalibrator, "platt": lambda: BetaCalibrator(platt=True)}[kind]().fit(p, y)
