"""
Claude-powered recommendation engine via OpenRouter.
Takes structured signals and returns a business-readable recommendation
with drivers, hedge horizon, and historical analogue.
"""
import json
import os

import httpx

from engine.signals import Signal

OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "gpt-4o")


def build_prompt(
    commodity: str,
    price_stats: dict,
    signals: list[Signal],
    agg_score: float,
    recommendation: str,
    cot_data: dict | None,
    cala_news: str | None,
    uploaded_data_summary: str | None,
) -> str:
    signal_summary = "\n".join(
        f"  - [{s.direction.upper()}] {s.name}: {s.detail}"
        for s in signals
    )

    cot_block = ""
    if cot_data and "error" not in cot_data and cot_data.get("mm_net_pct") is not None:
        cot_block = f"""
COT (Commitments of Traders — CFTC):
  Market: {cot_data.get('market', 'N/A')}
  Report date: {cot_data.get('report_date', 'N/A')}
  Managed Money net long: {cot_data.get('mm_net_pct', 'N/A')}% of open interest
  Week-on-week change: {cot_data.get('mm_net_pct_change', 'N/A')}pp
  Open interest: {cot_data.get('open_interest', 'N/A'):,} contracts
"""

    news_block = f"\nRecent market news/analysis (from Cala.ai):\n{cala_news[:1500]}\n" if cala_news else ""
    internal_block = f"\nInternal Damm data summary:\n{uploaded_data_summary}\n" if uploaded_data_summary else ""

    return f"""You are a commodity procurement advisor for Damm, a major Spanish brewery. Your job is to provide a clear, evidence-backed purchasing recommendation.

COMMODITY: {commodity.upper()}
CURRENT PRICE: {price_stats.get('current', 'N/A'):.2f} {price_stats.get('unit', '')}
SIGNAL SCORE: {agg_score:.2f} (scale: -1.0 bearish → +1.0 bullish)
SYSTEM RECOMMENDATION: {recommendation}

SIGNALS DETECTED:
{signal_summary}
{cot_block}{news_block}{internal_block}

TASK: Write a procurement recommendation for Damm's purchasing team. Be direct and actionable.

Respond in this exact JSON format:
{{
  "recommendation": "{recommendation}",
  "confidence": "HIGH|MEDIUM|LOW",
  "headline": "one sentence capturing the core reason for this recommendation",
  "hedge_horizon": "e.g. '2-3 months' or 'N/A' if not applicable",
  "top_drivers": [
    {{"signal": "driver name", "direction": "bullish|bearish", "explanation": "1-2 sentences"}},
    {{"signal": "driver name", "direction": "bullish|bearish", "explanation": "1-2 sentences"}},
    {{"signal": "driver name", "direction": "bullish|bearish", "explanation": "1-2 sentences"}}
  ],
  "historical_analogue": "brief description of a similar historical episode and what happened, or null",
  "action": "specific, concrete action Damm should take this week",
  "risks": "key risk that could invalidate this recommendation"
}}

Be specific. Use the actual numbers from the signals. Write as if briefing a CFO."""


def generate_recommendation(
    commodity: str,
    price_stats: dict,
    signals: list[Signal],
    agg_score: float,
    recommendation: str,
    cot_data: dict | None = None,
    cala_news: str | None = None,
    uploaded_data_summary: str | None = None,
) -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return {
            "recommendation": recommendation,
            "confidence": "N/A",
            "headline": "Configure OPENROUTER_API_KEY to enable AI-powered explanations.",
            "hedge_horizon": "N/A",
            "top_drivers": [],
            "historical_analogue": None,
            "action": "Add OPENROUTER_API_KEY to .env file.",
            "risks": "N/A",
        }

    prompt = build_prompt(
        commodity, price_stats, signals, agg_score,
        recommendation, cot_data, cala_news, uploaded_data_summary
    )

    try:
        resp = httpx.post(
            f"{OPENAI_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": DEFAULT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1024,
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "recommendation": recommendation,
            "confidence": "MEDIUM",
            "headline": raw[:200] if "raw" in dir() else "Could not parse response.",
            "hedge_horizon": "N/A",
            "top_drivers": [],
            "historical_analogue": None,
            "action": "See raw output above.",
            "risks": "N/A",
        }
    except Exception as e:
        return {
            "recommendation": recommendation,
            "confidence": "LOW",
            "headline": f"Error calling OpenRouter API: {e}",
            "hedge_horizon": "N/A",
            "top_drivers": [],
            "historical_analogue": None,
            "action": "Check OPENROUTER_API_KEY and network connection.",
            "risks": "N/A",
        }
