"""
Buy timing and quantity recommendation engine.
Answers the Damm rep's question: "buy how much, and when?"

Inputs: signal score, forecast, current price, optional annual volume.
Output: structured recommendation with specific dates and quantities.
"""
from dataclasses import dataclass, field
from datetime import date, timedelta
import numpy as np


@dataclass
class QuantityRecommendation:
    action: str                      # BUY NOW / HEDGE / MONITOR / WAIT
    buy_pct_of_quarter: float        # % of next quarter's volume to buy now
    hedge_pct_of_quarter: float      # % to hedge via forward contract
    defer_pct_of_quarter: float      # % to leave open / defer
    execute_by: date                 # deadline for immediate action
    review_by: date                  # next decision point
    contract_type: str               # Spot / 3-month forward / 6-month forward
    hedge_horizon_weeks: int         # suggested forward contract length
    volume_tonnes: float | None      # absolute tonnes (if annual_volume provided)
    hedge_volume_tonnes: float | None
    rationale: str
    price_risk: str                  # upside / downside risk summary
    estimated_saving_pct: float | None  # estimated % saving vs waiting


def recommend(
    commodity: str,
    signal_score: float,
    recommendation: str,           # BUY NOW / HEDGE / MONITOR / WAIT
    current_price: float | None,
    forecast_slope_per_week: float | None = None,   # from barley model
    annual_volume_tonnes: float | None = None,       # user-provided
    today: date | None = None,
) -> QuantityRecommendation:

    today = today or date.today()
    quarter_volume = (annual_volume_tonnes / 4) if annual_volume_tonnes else None

    # ── Timing thresholds based on signal score ───────────────────────────────
    if signal_score >= 0.5:           # strong buy
        buy_pct      = 0.75
        hedge_pct    = 0.15
        defer_pct    = 0.10
        execute_days = 3
        review_days  = 14
        horizon_w    = 12
        contract     = "3–6M forward"
        rationale    = (
            f"Signal score {signal_score:+.2f} is strongly bullish. "
            "Multiple indicators align: rising momentum, elevated speculative positioning, "
            "and rising energy costs. Delay increases cost. "
            "Secure 75% of next quarter's volume immediately."
        )
        price_risk   = "High upside risk — prices likely to continue rising."
    elif signal_score >= 0.25:        # moderate buy / hedge
        buy_pct      = 0.50
        hedge_pct    = 0.30
        defer_pct    = 0.20
        execute_days = 7
        review_days  = 21
        horizon_w    = 8
        contract     = "3M forward"
        rationale    = (
            f"Signal score {signal_score:+.2f} is moderately bullish. "
            "Mixed signals with upward bias. Recommended split: "
            "50% spot purchase now, 30% forward hedge, 20% deferred."
        )
        price_risk   = "Moderate upside risk — partial coverage is prudent."
    elif signal_score >= 0.0:         # monitor
        buy_pct      = 0.20
        hedge_pct    = 0.20
        defer_pct    = 0.60
        execute_days = 14
        review_days  = 14
        horizon_w    = 4
        contract     = "Short spot"
        rationale    = (
            f"Signal score {signal_score:+.2f} is neutral. "
            "Market direction is unclear. Cover minimum operational needs (~20%) "
            "and monitor for a clearer signal in 2 weeks."
        )
        price_risk   = "Balanced risk — no strong directional bias."
    else:                              # wait
        buy_pct      = 0.10
        hedge_pct    = 0.05
        defer_pct    = 0.85
        execute_days = 30
        review_days  = 14
        horizon_w    = 0
        contract     = "Spot (min)"
        rationale    = (
            f"Signal score {signal_score:+.2f} is bearish. "
            "Prices likely to soften. Buy only operational minimums now. "
            f"Revisit in {review_days} days for a better entry."
        )
        price_risk   = "Downside opportunity — waiting should yield savings."

    execute_by = today + timedelta(days=execute_days)
    review_by  = today + timedelta(days=review_days)

    # Skip weekends for execute_by
    while execute_by.weekday() >= 5:
        execute_by += timedelta(days=1)

    # Absolute volumes
    vol_tonnes        = round(quarter_volume * buy_pct)   if quarter_volume else None
    hedge_vol_tonnes  = round(quarter_volume * hedge_pct) if quarter_volume else None

    # Estimated saving if we act now vs waiting (based on forecast slope)
    estimated_saving_pct = None
    if forecast_slope_per_week is not None and current_price and current_price > 0:
        price_in_n_weeks = current_price + forecast_slope_per_week * execute_days / 7
        estimated_saving_pct = round((price_in_n_weeks - current_price) / current_price * 100, 2)

    return QuantityRecommendation(
        action=recommendation,
        buy_pct_of_quarter=buy_pct,
        hedge_pct_of_quarter=hedge_pct,
        defer_pct_of_quarter=defer_pct,
        execute_by=execute_by,
        review_by=review_by,
        contract_type=contract,
        hedge_horizon_weeks=horizon_w,
        volume_tonnes=vol_tonnes,
        hedge_volume_tonnes=hedge_vol_tonnes,
        rationale=rationale,
        price_risk=price_risk,
        estimated_saving_pct=estimated_saving_pct,
    )
