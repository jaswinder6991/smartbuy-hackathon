"""
Market data via yfinance.
Tickers used:
  ALI=F  - COMEX Aluminium futures (USD/tonne proxy)
  NG=F   - Natural Gas (energy cost input for smelting)
  DX-Y.NYB - USD Index (FX impact on EUR cost of USD-priced commodities)
  ZW=F   - Wheat (barley proxy, no barley futures on US exchanges)
  CL=F   - Crude Oil (PET upstream driver)
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

COMMODITY_CONFIG = {
    "aluminium": {
        "ticker": "ALI=F",
        "unit": "USD/tonne",
        "description": "COMEX Aluminium Futures",
        "aux": {
            "energy": "NG=F",
            "usd": "DX-Y.NYB",
        },
    },
    "pet": {
        "ticker": "CL=F",
        "unit": "USD/barrel",
        "description": "Crude Oil (PET upstream proxy)",
        "aux": {
            "usd": "DX-Y.NYB",
        },
    },
    "energy": {
        "ticker": "NG=F",
        "unit": "USD/MMBtu",
        "description": "Natural Gas Futures (TTF proxy)",
        "aux": {
            "usd": "DX-Y.NYB",
        },
    },
    "barley": {
        "ticker": "ZW=F",
        "unit": "USc/bushel",
        "description": "Wheat Futures (barley proxy)",
        "aux": {
            "usd": "DX-Y.NYB",
        },
    },
}


def fetch_price_history(ticker: str, period: str = "1y") -> pd.DataFrame | None:
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df.empty:
            return None
        return df
    except Exception:
        return None


def compute_price_stats(df: pd.DataFrame) -> dict:
    close = df["Close"].squeeze().dropna()
    if len(close) < 5:
        return {}

    current = float(close.iloc[-1])
    prev_5d = float(close.iloc[-5]) if len(close) >= 5 else None
    prev_20d = float(close.iloc[-20]) if len(close) >= 20 else None
    prev_60d = float(close.iloc[-60]) if len(close) >= 60 else None

    high_52w = float(close.max())
    low_52w = float(close.min())

    # Volatility: 20-day annualised
    returns = close.pct_change().dropna()
    vol_20d = float(returns.tail(20).std() * np.sqrt(252) * 100) if len(returns) >= 20 else None

    return {
        "current": current,
        "mom_5d": (current / prev_5d - 1) * 100 if prev_5d else None,
        "mom_20d": (current / prev_20d - 1) * 100 if prev_20d else None,
        "mom_60d": (current / prev_60d - 1) * 100 if prev_60d else None,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "pct_from_high": (current / high_52w - 1) * 100,
        "pct_from_low": (current / low_52w - 1) * 100,
        "vol_20d_annualised": vol_20d,
        "dates": close.index.tolist(),
        "prices": close.tolist(),
    }


def fetch_all_data(commodity: str) -> dict:
    config = COMMODITY_CONFIG.get(commodity)
    if not config:
        return {}

    result = {}

    df_main = fetch_price_history(config["ticker"])
    if df_main is not None:
        result["price"] = compute_price_stats(df_main)
        result["price"]["raw_df"] = df_main
        result["price"]["ticker"] = config["ticker"]
        result["price"]["description"] = config["description"]
        result["price"]["unit"] = config["unit"]

    for aux_name, aux_ticker in config.get("aux", {}).items():
        df_aux = fetch_price_history(aux_ticker)
        if df_aux is not None:
            result[aux_name] = compute_price_stats(df_aux)
            result[aux_name]["ticker"] = aux_ticker

    return result
