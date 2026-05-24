"""
Signal computation layer.
Each signal returns a score (-1 bearish → 0 neutral → +1 bullish) and a label.
Bullish = prices likely rising → Damm should buy/hedge sooner.
Bearish = prices likely falling → Damm can wait.
"""
from dataclasses import dataclass


@dataclass
class Signal:
    name: str
    score: float       # -1 to +1
    direction: str     # "bullish" | "bearish" | "neutral" | "warning"
    label: str         # one-line for UI
    detail: str        # longer explanation for Claude context
    weight: float = 1.0


def compute_signals(market_data: dict, cot_data: dict | None) -> list[Signal]:
    signals = []
    price = market_data.get("price", {})
    energy = market_data.get("energy", {})
    usd = market_data.get("usd", {})

    # --- 1. Short-term momentum (20d) ---
    mom_20d = price.get("mom_20d")
    if mom_20d is not None:
        if mom_20d > 4:
            signals.append(Signal(
                name="Price Momentum (20d)",
                score=1.0,
                direction="bullish",
                label=f"Price up {mom_20d:.1f}% in 20 days — rising fast",
                detail=f"20-day price momentum is +{mom_20d:.1f}%. Prices are accelerating upward. Delay increases cost.",
                weight=1.5,
            ))
        elif mom_20d > 1.5:
            signals.append(Signal(
                name="Price Momentum (20d)",
                score=0.5,
                direction="bullish",
                label=f"Price up {mom_20d:.1f}% in 20 days — mild uptrend",
                detail=f"20-day momentum is +{mom_20d:.1f}%. Moderate upward drift.",
                weight=1.5,
            ))
        elif mom_20d < -4:
            signals.append(Signal(
                name="Price Momentum (20d)",
                score=-1.0,
                direction="bearish",
                label=f"Price down {mom_20d:.1f}% in 20 days — falling",
                detail=f"20-day momentum is {mom_20d:.1f}%. Prices declining — waiting may yield savings.",
                weight=1.5,
            ))
        elif mom_20d < -1.5:
            signals.append(Signal(
                name="Price Momentum (20d)",
                score=-0.5,
                direction="bearish",
                label=f"Price down {mom_20d:.1f}% in 20 days — mild downtrend",
                detail=f"20-day momentum is {mom_20d:.1f}%. Mild softening.",
                weight=1.5,
            ))
        else:
            signals.append(Signal(
                name="Price Momentum (20d)",
                score=0.0,
                direction="neutral",
                label=f"Price stable ({mom_20d:+.1f}% in 20 days)",
                detail=f"Price momentum is flat at {mom_20d:.1f}% over 20 days.",
                weight=1.5,
            ))

    # --- 2. Medium-term momentum (60d) ---
    mom_60d = price.get("mom_60d")
    if mom_60d is not None:
        if mom_60d > 8:
            signals.append(Signal(
                name="Price Trend (60d)",
                score=0.8,
                direction="bullish",
                label=f"Strong 60-day uptrend (+{mom_60d:.1f}%)",
                detail=f"Sustained 60-day appreciation of {mom_60d:.1f}% suggests structural demand.",
                weight=1.0,
            ))
        elif mom_60d < -8:
            signals.append(Signal(
                name="Price Trend (60d)",
                score=-0.8,
                direction="bearish",
                label=f"Strong 60-day downtrend ({mom_60d:.1f}%)",
                detail=f"Sustained 60-day decline of {mom_60d:.1f}% suggests oversupply or demand weakness.",
                weight=1.0,
            ))
        else:
            signals.append(Signal(
                name="Price Trend (60d)",
                score=0.0,
                direction="neutral",
                label=f"60-day trend neutral ({mom_60d:+.1f}%)",
                detail=f"No clear directional trend over 60 days.",
                weight=1.0,
            ))

    # --- 3. Price position vs 52-week range ---
    pct_from_high = price.get("pct_from_high")
    pct_from_low = price.get("pct_from_low")
    if pct_from_high is not None and pct_from_low is not None:
        if pct_from_high > -5:
            signals.append(Signal(
                name="52-Week Range",
                score=0.8,
                direction="warning",
                label=f"Near 52-week high ({pct_from_high:.1f}% below peak)",
                detail=f"Price is {pct_from_high:.1f}% from its 52-week high. Elevated level — hedge to protect against further rises.",
                weight=0.8,
            ))
        elif pct_from_high < -25:
            signals.append(Signal(
                name="52-Week Range",
                score=-0.5,
                direction="opportunity",
                label=f"Well below 52-week high ({pct_from_high:.1f}%) — potential dip",
                detail=f"Price is {abs(pct_from_high):.1f}% below 52-week high. Historically attractive entry zone.",
                weight=0.8,
            ))
        else:
            signals.append(Signal(
                name="52-Week Range",
                score=0.0,
                direction="neutral",
                label=f"Mid-range ({pct_from_high:.1f}% from high, +{pct_from_low:.1f}% from low)",
                detail=f"Price sitting in the middle of its 52-week band.",
                weight=0.8,
            ))

    # --- 4. Volatility ---
    vol = price.get("vol_20d_annualised")
    if vol is not None:
        if vol > 40:
            signals.append(Signal(
                name="Volatility",
                score=0.5,
                direction="warning",
                label=f"High volatility ({vol:.0f}% annualised) — hedge to reduce risk",
                detail=f"Annualised 20-day volatility of {vol:.0f}% is elevated. High uncertainty argues for hedging.",
                weight=0.7,
            ))
        elif vol < 15:
            signals.append(Signal(
                name="Volatility",
                score=-0.2,
                direction="neutral",
                label=f"Low volatility ({vol:.0f}% annualised) — stable market",
                detail=f"Low volatility of {vol:.0f}% suggests range-bound market. Less urgency to act.",
                weight=0.7,
            ))
        else:
            signals.append(Signal(
                name="Volatility",
                score=0.0,
                direction="neutral",
                label=f"Normal volatility ({vol:.0f}% annualised)",
                detail=f"Volatility within normal range.",
                weight=0.7,
            ))

    # --- 5. Energy cost signal (for aluminium/energy) ---
    energy_mom = energy.get("mom_20d")
    if energy_mom is not None:
        if energy_mom > 8:
            signals.append(Signal(
                name="Energy Cost (Gas)",
                score=0.8,
                direction="bullish",
                label=f"Gas prices up {energy_mom:.1f}% — aluminium smelting costs rising",
                detail=f"Natural gas up {energy_mom:.1f}% in 20 days. Smelting is energy-intensive; higher energy costs flow into aluminium prices.",
                weight=1.0,
            ))
        elif energy_mom < -8:
            signals.append(Signal(
                name="Energy Cost (Gas)",
                score=-0.5,
                direction="bearish",
                label=f"Gas prices down {energy_mom:.1f}% — production cost relief",
                detail=f"Natural gas down {energy_mom:.1f}%. Production cost deflation may soften aluminium prices.",
                weight=1.0,
            ))
        else:
            signals.append(Signal(
                name="Energy Cost (Gas)",
                score=0.0,
                direction="neutral",
                label=f"Gas prices stable ({energy_mom:+.1f}%)",
                detail=f"Energy costs not moving significantly.",
                weight=1.0,
            ))

    # --- 6. USD/FX signal ---
    usd_mom = usd.get("mom_20d")
    if usd_mom is not None:
        if usd_mom > 2:
            signals.append(Signal(
                name="USD Strength (FX)",
                score=0.7,
                direction="bullish",
                label=f"USD strengthening ({usd_mom:+.1f}%) — EUR cost of USD commodities rising",
                detail=f"USD index up {usd_mom:.1f}% vs EUR. Since aluminium is USD-priced, Damm's EUR-denominated cost increases even if USD price holds.",
                weight=0.9,
            ))
        elif usd_mom < -2:
            signals.append(Signal(
                name="USD Strength (FX)",
                score=-0.7,
                direction="bearish",
                label=f"USD weakening ({usd_mom:+.1f}%) — EUR cost of commodities falling",
                detail=f"USD index down {abs(usd_mom):.1f}%. EUR buyers benefit from FX tailwind.",
                weight=0.9,
            ))
        else:
            signals.append(Signal(
                name="USD Strength (FX)",
                score=0.0,
                direction="neutral",
                label=f"USD/EUR stable ({usd_mom:+.1f}%)",
                detail=f"No meaningful FX impact on EUR procurement cost.",
                weight=0.9,
            ))

    # --- 7. COT — "smart money" positioning ---
    if cot_data and "error" not in cot_data and cot_data.get("mm_net_pct") is not None:
        mm_pct = cot_data["mm_net_pct"]
        mm_chg = cot_data.get("mm_net_pct_change")

        if mm_pct > 15 and (mm_chg is None or mm_chg >= 0):
            signals.append(Signal(
                name="COT — Managed Money",
                score=1.0,
                direction="bullish",
                label=f"Hedge funds net long {mm_pct:.0f}% of OI — smart money expects price rise",
                detail=f"CFTC Commitments of Traders: managed money is net long {mm_pct:.0f}% of open interest"
                       + (f", up {mm_chg:+.1f}pp week-on-week" if mm_chg else "")
                       + ". This is the signal large funds use to position ahead of moves.",
                weight=1.3,
            ))
        elif mm_pct > 5:
            signals.append(Signal(
                name="COT — Managed Money",
                score=0.4,
                direction="bullish",
                label=f"Hedge funds modestly net long ({mm_pct:.0f}% of OI)",
                detail=f"Managed money net long {mm_pct:.0f}% of open interest. Mild bullish bias.",
                weight=1.3,
            ))
        elif mm_pct < -10:
            signals.append(Signal(
                name="COT — Managed Money",
                score=-1.0,
                direction="bearish",
                label=f"Hedge funds net SHORT {abs(mm_pct):.0f}% — smart money bearish",
                detail=f"Managed money net short {abs(mm_pct):.0f}% of open interest. Speculators expect price falls.",
                weight=1.3,
            ))
        else:
            signals.append(Signal(
                name="COT — Managed Money",
                score=0.0,
                direction="neutral",
                label=f"Hedge fund positioning neutral ({mm_pct:+.0f}% net)",
                detail=f"Managed money is balanced at {mm_pct:.0f}% net long of open interest.",
                weight=1.3,
            ))

    return signals


def aggregate_signals(signals: list[Signal]) -> tuple[float, str, str]:
    """Returns (score, recommendation, color)."""
    if not signals:
        return 0.0, "MONITOR", "gray"

    total_weight = sum(s.weight for s in signals)
    weighted_score = sum(s.score * s.weight for s in signals) / total_weight

    if weighted_score >= 0.4:
        return weighted_score, "BUY NOW", "#00b050"
    elif weighted_score >= 0.15:
        return weighted_score, "HEDGE", "#ff8c00"
    elif weighted_score >= -0.1:
        return weighted_score, "MONITOR", "#0070c0"
    else:
        return weighted_score, "WAIT", "#7030a0"
