"""Rainfall-trigger nowcast layer (LHASA-style decision matrix).

Why this exists: the training data pairs every landslide with a non-landslide point on the
*same date* 5–20 km away, so both share nearly the same storm. The ML model therefore learns
WHERE landslides happen (susceptibility) but cannot learn WHEN (rainfall ablation: ΔAUC ≈ 0).
Operational systems such as NASA's LHASA solve this by combining a susceptibility map with a
rainfall trigger. We do the same, keeping the two signals separate and transparent:

  * susceptibility  – calibrated ML probability (validated, spatial CV)
  * trigger_ratio   – max over durations D = 1..7 days of cumulative rain / Caine (1980) global
                      intensity–duration threshold  I = 14.82 · D_h^-0.39  (mm/h)
  * nowcast         – decision matrix of the two (rule-based; not fitted to this dataset)
"""
from __future__ import annotations

import numpy as np


def caine_threshold_mm(days: int) -> float:
    hours = 24.0 * days
    return 14.82 * hours ** -0.39 * hours


def trigger_ratio(rain_days) -> float:
    """rain_days[0] = target day, rain_days[k] = k days before."""
    r = np.nan_to_num(np.asarray(rain_days, dtype=float), nan=0.0)
    cum = np.cumsum(r[:7])
    return float(max(cum[d - 1] / caine_threshold_mm(d) for d in range(1, len(cum) + 1)))


def nowcast(susceptibility: float, ratio: float) -> str:
    if ratio >= 1.0:
        return "warning" if susceptibility >= 0.55 else ("watch" if susceptibility >= 0.35 else "advisory")
    if ratio >= 0.5:
        return "watch" if susceptibility >= 0.75 else ("advisory" if susceptibility >= 0.55 else "none")
    return "none"
