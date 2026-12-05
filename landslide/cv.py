"""Out-of-fold prediction helper (features are fit inside each fold -> no leakage)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone


def oof_predict(make_model: Callable[[], object], df: pd.DataFrame, folds, X: pd.DataFrame | None = None) -> np.ndarray:
    X = df if X is None else X
    y = df["label"].to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, te in folds:
        m = make_model()
        m = clone(m) if hasattr(m, "get_params") else m
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof
