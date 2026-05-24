"""
ORDI Barley Forecasting — fit_predict
Damm x Engineering HUB Hackathon

The series has lag-1 autocorrelation of 0.999 and is extremely smooth.
The baseline (repeat last value) fails because it ignores the recent trend.
The winning approach: blend short-window OLS trend with Holt's exponential
smoothing — captures the weekly drift without overfitting.

Runs in milliseconds. No ML training loop needed.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def _ols_trend(y: np.ndarray, window: int, horizon: int) -> np.ndarray:
    """
    Fit OLS on the last `window` observations, extrapolate `horizon` steps.
    Captures the recent linear drift cleanly.
    """
    recent = y[-window:]
    x = np.arange(len(recent)).reshape(-1, 1)
    model = LinearRegression().fit(x, recent)
    x_future = np.arange(len(recent), len(recent) + horizon).reshape(-1, 1)
    return model.predict(x_future)


def _holt_forecast(y: np.ndarray, horizon: int, alpha: float = 0.3, beta: float = 0.1) -> np.ndarray:
    """
    Holt's double exponential smoothing (level + trend).
    No external deps — implemented directly.
    alpha: smoothing factor for level
    beta:  smoothing factor for trend
    """
    level = y[0]
    trend = y[1] - y[0]

    for val in y[1:]:
        prev_level = level
        level = alpha * val + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend

    return np.array([level + trend * h for h in range(1, horizon + 1)])


def fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    future_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """
    Drop-in replacement for the challenge baseline.

    Strategy: blend three complementary trend estimates.
    - Short OLS trend (8w): captures very recent momentum
    - Medium OLS trend (26w): captures seasonal half-year drift
    - Holt smoothing: data-driven exponential trend
    """
    y = train_df.sort_values("ds")["y"].values

    short_trend  = _ols_trend(y, window=8,  horizon=horizon)
    medium_trend = _ols_trend(y, window=26, horizon=horizon)
    holt_preds   = _holt_forecast(y, horizon=horizon, alpha=0.3, beta=0.1)

    # Blend: weight toward short-term signal, anchor with medium trend
    blended = 0.5 * short_trend + 0.3 * medium_trend + 0.2 * holt_preds

    return blended
