"""
CFTC Commitments of Traders (COT) — Disaggregated Futures.
Downloads the current year's public data file (no API key needed).
Shows how large speculators (Managed Money) are positioned.
This is the "smart money" signal Damm asked about.
"""
import io
import zipfile
from datetime import datetime

import httpx
import pandas as pd

COT_URL = "https://www.cftc.gov/files/dea/history/fut_disagg_txt_2025.zip"
COT_FILENAME = "f_year_disagg.txt"

COMMODITY_SEARCH = {
    "aluminium": ["ALUMINUM", "ALUMINIUM"],
    "energy": ["NATURAL GAS", "HENRY HUB", "E-MINI NATURAL GAS"],
    "pet": ["CRUDE OIL", "LIGHT SWEET CRUDE"],
    "barley": ["WHEAT", "CORN"],  # barley proxy
}


def fetch_cot(commodity: str) -> dict | None:
    keywords = COMMODITY_SEARCH.get(commodity, [])
    if not keywords:
        return None

    try:
        resp = httpx.get(COT_URL, timeout=30, follow_redirects=True)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            names = z.namelist()
            fname = next((n for n in names if n.lower().endswith(".txt")), names[0])
            with z.open(fname) as f:
                df = pd.read_csv(f, low_memory=False)

        # Normalise column names
        df.columns = [c.strip() for c in df.columns]

        # Find the market name column
        market_col = next(
            (c for c in df.columns if "market" in c.lower() and "exchange" in c.lower()),
            df.columns[0],
        )

        mask = df[market_col].str.upper().str.contains(
            "|".join(keywords), na=False
        )
        subset = df[mask].copy()

        if subset.empty:
            return None

        # Date column
        date_col = next(
            (c for c in subset.columns if "date" in c.lower() and "form" in c.lower()),
            None,
        )
        if date_col:
            subset[date_col] = pd.to_datetime(subset[date_col], format="%y%m%d", errors="coerce")
            subset = subset.sort_values(date_col, ascending=False)

        row = subset.iloc[0]

        # Extract managed money positions
        mm_long = _get_col(row, ["M_Money_Positions_Long_All", "M_Money_Long_All"])
        mm_short = _get_col(row, ["M_Money_Positions_Short_All", "M_Money_Short_All"])
        open_interest = _get_col(row, ["Open_Interest_All"])

        if mm_long is None or mm_short is None:
            return None

        mm_net = mm_long - mm_short
        mm_net_pct = (mm_net / open_interest * 100) if open_interest else None

        # Previous week for change calculation
        prev_row = subset.iloc[1] if len(subset) > 1 else None
        prev_mm_long = _get_col(prev_row, ["M_Money_Positions_Long_All", "M_Money_Long_All"]) if prev_row is not None else None
        prev_mm_short = _get_col(prev_row, ["M_Money_Positions_Short_All", "M_Money_Short_All"]) if prev_row is not None else None
        prev_open_interest = _get_col(prev_row, ["Open_Interest_All"]) if prev_row is not None else None

        prev_mm_net_pct = None
        if prev_mm_long is not None and prev_mm_short is not None and prev_open_interest:
            prev_mm_net_pct = ((prev_mm_long - prev_mm_short) / prev_open_interest * 100)

        report_date = str(row.get(date_col, "unknown")) if date_col else "unknown"
        market_name = str(row.get(market_col, ""))

        return {
            "market": market_name,
            "report_date": report_date,
            "mm_long": int(mm_long),
            "mm_short": int(mm_short),
            "mm_net": int(mm_net),
            "open_interest": int(open_interest) if open_interest else None,
            "mm_net_pct": round(mm_net_pct, 2) if mm_net_pct is not None else None,
            "mm_net_pct_change": round(mm_net_pct - prev_mm_net_pct, 2) if (mm_net_pct and prev_mm_net_pct) else None,
        }

    except Exception as e:
        return {"error": str(e)}


def _get_col(row, candidates):
    if row is None:
        return None
    for c in candidates:
        if c in row.index:
            try:
                return float(row[c])
            except (ValueError, TypeError):
                pass
    # Fuzzy match
    for c in row.index:
        for cand in candidates:
            key = cand.lower().replace("_", "")
            col_key = c.lower().replace("_", "")
            if key in col_key:
                try:
                    return float(row[c])
                except (ValueError, TypeError):
                    pass
    return None
