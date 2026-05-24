"""
Cala Intelligence Signal Extractor.

Uses Cala's query API to fetch structured knowledge about a commodity,
then uses OpenAI gpt-4o-mini to classify that knowledge into quantified
signals (-1 bearish → +1 bullish) that feed directly into the recommendation engine.

Cala is a genuine upstream input here, not a text decoration layer.
"""
import json
import os

import httpx

from data.cala_client import CalaClient
from engine.signals import Signal

OPENAI_BASE = "https://api.openai.com/v1"

# Targeted NL queries per commodity — designed to surface supply, demand,
# weather/geopolitical, and structural market intelligence from Cala's graph.
# Cala QL queries — dot-notation filter syntax returning structured entity rows.
# 2 per commodity: one for supply-side players, one for demand-side players.
COMMODITY_QL_QUERIES: dict[str, list[str]] = {
    "barley": [
        "companies.industry=malting",                    # maltsters — direct barley buyers
        "companies.industry=brewing.location=Europe",    # brewers — end demand
    ],
    "aluminium": [
        "companies.industry=aluminium",                  # smelters & producers
        "companies.industry=mining.commodity=bauxite",   # upstream supply
    ],
    "pet": [
        "companies.industry=petrochemicals",             # PTA/MEG feedstock producers
        "companies.industry=packaging",                  # demand side
    ],
    "energy": [
        "companies.industry=natural_gas",                # gas producers & traders
        "companies.industry=energy.location=Europe",     # European energy market
    ],
}

# Search API queries — natural language, returns narrative analysis + citations.
COMMODITY_SEARCH_QUERIES: dict[str, str] = {
    "barley":    "European malting barley supply harvest outlook price drivers 2025",
    "aluminium": "aluminium supply demand outlook LME price drivers 2025",
    "pet":       "PET resin PTA MEG feedstock supply demand price outlook 2025",
    "energy":    "European natural gas TTF supply demand price outlook 2025",
}

EXTRACTION_PROMPT = """You are a commodity procurement analyst for Damm, a major European brewery.
Below are results from Cala.ai's knowledge graph about {commodity} markets.

There are two data types:
- "cala_ql": structured entity rows from Cala's knowledge graph (real companies, capacities, supply chain players)
- "search": narrative market analysis from Cala's search API with citations

CALA DATA:
{cala_data}

Extract exactly 4 procurement signals. Each signal quantifies whether Damm should buy {commodity} now (bullish) or wait (bearish).

Return ONLY valid JSON:
{{
  "signals": [
    {{
      "name": "Supply Outlook",
      "score": 0.0,
      "direction": "neutral",
      "label": "One line, max 80 chars — name specific companies or figures from Cala if available",
      "detail": "1-2 sentences citing evidence from the Cala data"
    }}
  ]
}}

Scoring: +1.0 = buy urgently (tight supply / surging demand), -1.0 = wait (oversupply / weak demand), 0.0 = neutral/no data.
direction: "bullish" if score > 0.1, "bearish" if score < -0.1, else "neutral".

Cover exactly these 4 topics:
1. Supply Outlook — production capacity, harvest, major suppliers found in Cala QL results
2. Demand Pressure — end-user competition, buyer concentration (e.g. AB InBev, Heineken for barley)
3. Geopolitical / Weather Risk — conflict, drought, logistics disruption
4. Market Structure — consolidation, pricing power, seasonal patterns

Name actual entities from the data (e.g. "Boortmalt controls 3.1M t capacity — supply concentrated").
If no useful Cala data for a topic: score=0.0, label="Insufficient Cala data"."""


def extract_cala_signals(commodity: str, cala_client: CalaClient) -> list[Signal]:
    """
    Run Cala QL queries + search API → OpenAI classification → list[Signal] for the engine.
    Returns empty list if either API is unavailable or all calls fail.
    """
    if not cala_client.is_configured():
        return []

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return []

    cala_results = []

    # Structured entity data via Cala QL (supply chain players, capacities, relationships)
    ql_queries = COMMODITY_QL_QUERIES.get(commodity, [])
    for q in ql_queries:
        result = cala_client.query(q, return_entities=True)
        if "error" not in result:
            cala_results.append({"type": "cala_ql", "query": q, "result": result})

    # Narrative market analysis via search API
    search_q = COMMODITY_SEARCH_QUERIES.get(commodity, f"{commodity} market supply demand outlook 2025")
    search_result = cala_client.search(search_q, return_entities=True)
    if "error" not in search_result:
        cala_results.append({"type": "search", "query": search_q, "result": search_result})

    if not cala_results:
        return []

    cala_data = json.dumps(cala_results, indent=2)[:5000]

    prompt = EXTRACTION_PROMPT.format(commodity=commodity, cala_data=cala_data)

    try:
        resp = httpx.post(
            f"{OPENAI_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 900,
                "response_format": {"type": "json_object"},
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(raw)
    except Exception:
        return []

    signals: list[Signal] = []
    for s in parsed.get("signals", []):
        try:
            signals.append(Signal(
                name=s["name"],
                score=float(s["score"]),
                direction=s.get("direction", "neutral"),
                label=s.get("label", ""),
                detail=s.get("detail", ""),
                weight=0.85,
            ))
        except (KeyError, ValueError):
            continue

    return signals
