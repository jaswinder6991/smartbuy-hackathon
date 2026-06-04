"""
SmartBuy — Procurement Intelligence Dashboard
Damm x Engineering HUB Hackathon

Tabs:
  1. Signal Analysis  — BUY/WAIT/HEDGE/MONITOR + quantity & timing
  2. Market Drivers   — Commodity impact graph (Cala entity graph + curated)
  3. Dataset & Forecast — Upload internal data → merge → barley forecast
"""
import os
import sys
import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from data.market_data import fetch_all_data, COMMODITY_CONFIG
from data.cot_data import fetch_cot
from data.cala_client import CalaClient
from engine.signals import compute_signals, aggregate_signals
from engine.recommender import generate_recommendation
from engine.quantity_advisor import recommend as quantity_recommend
from engine.commodity_graph import get_graph_data, build_impact_chart, build_cala_entity_graph
from data.cala_signal_extractor import extract_cala_signals

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartBuy — Procurement Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Base ──────────────────────────────────────────────── */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.stApp { background: #f1f5f9 !important; }
.main .block-container { padding-top: 1.5rem !important; padding-bottom: 2rem !important; }

/* ── Sidebar ───────────────────────────────────────────── */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background: #0f172a !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stCaption { color: #94a3b8 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #f8fafc !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.08) !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #f1f5f9 !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #f1f5f9 !important;
    border-radius: 8px !important;
}

/* ── Typography ────────────────────────────────────────── */
h1 { font-weight: 900 !important; color: #0f172a !important; letter-spacing: -0.5px !important; }
h2 { font-weight: 700 !important; color: #1e293b !important; }
h3 { font-weight: 600 !important; color: #334155 !important; }

/* ── Metrics ───────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: white !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 18px 22px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05) !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.6px !important;
    color: #64748b !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    color: #0f172a !important;
}

/* ── Tabs ──────────────────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: white !important;
    border-radius: 12px !important;
    padding: 4px !important;
    border: 1px solid #e2e8f0 !important;
    gap: 2px !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    color: #64748b !important;
    padding: 8px 16px !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: #0f172a !important;
    color: white !important;
}

/* ── Primary button ────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: #C8102E !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.2px !important;
    padding: 0.65rem 1.4rem !important;
    box-shadow: 0 2px 8px rgba(200,16,46,0.3) !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="primary"]:hover {
    background: #a50d26 !important;
    box-shadow: 0 4px 16px rgba(200,16,46,0.4) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:not([kind="primary"]) {
    border-radius: 8px !important;
    font-weight: 600 !important;
    border: 1px solid #e2e8f0 !important;
}

/* ── Expanders ─────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: white !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
}

/* ── Alerts & info boxes ───────────────────────────────── */
[data-testid="stAlert"] { border-radius: 10px !important; }

/* ── DataFrame ─────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 12px !important; overflow: hidden; }

/* ── Divider ───────────────────────────────────────────── */
hr { border-color: #e2e8f0 !important; margin: 1.5rem 0 !important; }

/* ── Status widget ─────────────────────────────────────── */
[data-testid="stStatus"] {
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
}

/* ── Recommendation card ───────────────────────────────── */
.rec-card {
    padding: 28px 36px;
    border-radius: 18px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}
.rec-buy     { background: linear-gradient(135deg,#f0fdf4,#dcfce7); border-left:6px solid #00b050; }
.rec-hedge   { background: linear-gradient(135deg,#fffbeb,#fef3c7); border-left:6px solid #f59e0b; }
.rec-monitor { background: linear-gradient(135deg,#eff6ff,#dbeafe); border-left:6px solid #2563eb; }
.rec-wait    { background: linear-gradient(135deg,#faf5ff,#ede9fe); border-left:6px solid #7c3aed; }
.rec-action  { font-size:2.6rem; font-weight:900; letter-spacing:-0.5px; line-height:1; margin-bottom:10px; }
.rec-buy .rec-action    { color:#00b050; }
.rec-hedge .rec-action  { color:#f59e0b; }
.rec-monitor .rec-action{ color:#2563eb; }
.rec-wait .rec-action   { color:#7c3aed; }
.rec-headline { font-size:1rem; font-weight:500; color:#334155; line-height:1.55; }

/* ── Quantity cards ────────────────────────────────────── */
.qty-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 22px 26px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
    height: 100%;
}
.qty-pct  { font-size:2.4rem; font-weight:900; line-height:1; margin-bottom:8px; }
.qty-label{ font-size:0.88rem; font-weight:600; color:#334155; }
.qty-sub  { font-size:0.76rem; color:#94a3b8; margin-top:4px; }

/* ── Upload steps ──────────────────────────────────────── */
.upload-step {
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 10px 18px;
    border-radius: 8px;
    margin-bottom: 10px;
    font-weight: 600;
    color: #1e40af;
    font-size: 0.9rem;
}

/* ── Source card override ──────────────────────────────── */
.src-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 10px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
<div style="padding:8px 0 20px">
  <div style="font-size:1.6rem;font-weight:900;color:#f8fafc;letter-spacing:-0.5px;line-height:1">
    SmartBuy
  </div>
  <div style="font-size:0.68rem;font-weight:700;color:#475569;letter-spacing:1.2px;
              text-transform:uppercase;margin-top:4px">
    Procurement Intelligence
  </div>
  <div style="height:1px;background:rgba(255,255,255,0.07);margin-top:16px"></div>
</div>
""", unsafe_allow_html=True)

    commodity = st.selectbox(
        "Raw material",
        options=["barley", "aluminium", "pet", "energy"],
        format_func=lambda x: {
            "aluminium": "🔩 Aluminium",
            "pet":       "🧴 PET (Plastic)",
            "energy":    "⚡ Energy (Gas/Electricity)",
            "barley":    "🌾 Barley",
        }[x],
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    annual_volume = st.number_input(
        "Annual volume (tonnes)",
        min_value=0, max_value=1_000_000, value=0, step=1000,
        help="Enter your annual procurement volume to get quantity-specific recommendations.",
    )
    annual_volume = annual_volume if annual_volume > 0 else None

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    run_btn = st.button("🔍 Analyse", type="primary", use_container_width=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    llm_ok  = bool(os.getenv("OPENROUTER_API_KEY"))
    cala_ok = bool(os.getenv("CALA_API_KEY"))
    st.markdown(f"""
<div style="display:flex;flex-direction:column;gap:6px">
  <div style="font-size:0.68rem;font-weight:700;color:#475569;letter-spacing:1px;
              text-transform:uppercase;margin-bottom:4px">API Status</div>
  <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);
              border-radius:8px;padding:9px 12px;border:1px solid rgba(255,255,255,0.06)">
    <div style="width:7px;height:7px;border-radius:50%;background:{'#22c55e' if llm_ok else '#ef4444'};flex-shrink:0"></div>
    <span style="font-size:0.8rem;color:#cbd5e1;flex:1">OpenAI</span>
    <span style="font-size:0.72rem;color:{'#22c55e' if llm_ok else '#ef4444'};font-weight:600">
      {'Connected' if llm_ok else 'Missing'}</span>
  </div>
  <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);
              border-radius:8px;padding:9px 12px;border:1px solid rgba(255,255,255,0.06)">
    <div style="width:7px;height:7px;border-radius:50%;background:{'#22c55e' if cala_ok else '#f59e0b'};flex-shrink:0"></div>
    <span style="font-size:0.8rem;color:#cbd5e1;flex:1">Cala.ai</span>
    <span style="font-size:0.72rem;color:{'#22c55e' if cala_ok else '#f59e0b'};font-weight:600">
      {'Connected' if cala_ok else 'Optional'}</span>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div style="position:absolute;bottom:24px;left:0;right:0;padding:0 24px">
  <div style="font-size:0.68rem;color:#334155;text-align:center">
    Damm × Engineering HUB Hackathon
  </div>
</div>
""", unsafe_allow_html=True)

# Initialise Cala client once (used across multiple tabs)
cala = CalaClient()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_signal, tab_graph, tab_dataset, tab_cala = st.tabs([
    "📊 Signal Analysis",
    "🕸️ Market Drivers",
    "📂 Dataset & Forecast",
    "🧪 Cala Entities (Beta)",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Signal Analysis
# ═══════════════════════════════════════════════════════════════════════════════
_commodity_icon = {"barley":"🌾","aluminium":"🔩","pet":"🧴","energy":"⚡"}

with tab_signal:
    st.markdown(f"""
<div style="margin-bottom:24px">
  <div style="font-size:0.72rem;font-weight:700;color:#C8102E;text-transform:uppercase;
              letter-spacing:1.2px;margin-bottom:6px">Procurement Intelligence</div>
  <div style="font-size:2rem;font-weight:900;color:#0f172a;letter-spacing:-0.5px;line-height:1">
    {_commodity_icon.get(commodity,'📦')} {commodity.capitalize()}
  </div>
  <div style="color:#64748b;font-size:0.88rem;margin-top:6px">
    Real-time signal analysis &nbsp;·&nbsp; {date.today().strftime('%d %B %Y')}
  </div>
</div>
""", unsafe_allow_html=True)

    if not run_btn:
        st.markdown("""
<div style="background:white;border:1px solid #e2e8f0;border-radius:18px;padding:48px 40px;
            text-align:center;margin-top:16px;box-shadow:0 2px 12px rgba(0,0,0,0.04)">
  <div style="font-size:2.5rem;margin-bottom:16px">📊</div>
  <div style="font-size:1.25rem;font-weight:800;color:#0f172a;margin-bottom:8px">Ready to analyse</div>
  <div style="color:#64748b;font-size:0.9rem;max-width:440px;margin:0 auto 28px;line-height:1.6">
    Select a commodity in the sidebar and click <b>Analyse</b> to run the full pipeline
  </div>
  <div style="display:flex;flex-direction:column;gap:8px;max-width:400px;margin:0 auto;text-align:left">
    <div style="background:#f8fafc;border-radius:10px;padding:10px 16px;font-size:0.84rem;color:#475569;
                border:1px solid #e2e8f0;display:flex;align-items:center;gap:10px">
      <span>📈</span><span><b>Yahoo Finance</b> — live futures prices & momentum</span>
    </div>
    <div style="background:#f8fafc;border-radius:10px;padding:10px 16px;font-size:0.84rem;color:#475569;
                border:1px solid #e2e8f0;display:flex;align-items:center;gap:10px">
      <span>📋</span><span><b>CFTC COT</b> — hedge fund smart money positioning</span>
    </div>
    <div style="background:#f8fafc;border-radius:10px;padding:10px 16px;font-size:0.84rem;color:#475569;
                border:1px solid #e2e8f0;display:flex;align-items:center;gap:10px">
      <span>🔷</span><span><b>Cala.ai</b> — supply chain knowledge graph signals</span>
    </div>
    <div style="background:#f8fafc;border-radius:10px;padding:10px 16px;font-size:0.84rem;color:#475569;
                border:1px solid #e2e8f0;display:flex;align-items:center;gap:10px">
      <span>🤖</span><span><b>OpenAI</b> — recommendation narrative & analysis</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
    else:
        with st.status("Running analysis pipeline...", expanded=True) as status:
            st.write("📈 Fetching market price data...")
            market_data = fetch_all_data(commodity)

            st.write("📋 Fetching CFTC COT (smart money positioning)...")
            cot_data = fetch_cot(commodity)

            cala_news = None  # covered by Cala signal extractor below

            st.write("🧮 Computing market signals...")
            signals = compute_signals(market_data, cot_data)
            base_score, base_rec, _ = aggregate_signals(signals)

            st.write("🔷 Querying Cala knowledge graph (supply chain + market narrative)...")
            cala_signals = extract_cala_signals(commodity, cala) if cala.is_configured() else []

            all_signals = signals + cala_signals
            agg_score, recommendation, rec_color = aggregate_signals(all_signals)

            st.write("📦 Computing quantity & timing recommendation...")
            price_stats = market_data.get("price", {})
            current_price = price_stats.get("current")

            mom_4w = price_stats.get("mom_20d")
            forecast_slope = None
            if current_price and mom_4w:
                forecast_slope = current_price * (mom_4w / 100) / 4

            qty_rec = quantity_recommend(
                commodity=commodity,
                signal_score=agg_score,
                recommendation=recommendation,
                current_price=current_price,
                forecast_slope_per_week=forecast_slope,
                annual_volume_tonnes=annual_volume,
                today=date.today(),
            )

            st.write("🤖 Generating AI recommendation...")
            ai_result = generate_recommendation(
                commodity=commodity,
                price_stats=price_stats,
                signals=all_signals,
                agg_score=agg_score,
                recommendation=recommendation,
                cot_data=cot_data,
                cala_news=cala_news,
            )
            status.update(label="✅ Analysis complete", state="complete", expanded=False)

        # ── Recommendation card ───────────────────────────────────────────────
        rec_class = {"BUY NOW": "rec-buy", "HEDGE": "rec-hedge",
                     "MONITOR": "rec-monitor", "WAIT": "rec-wait"}.get(recommendation, "rec-monitor")
        headline  = ai_result.get("headline", qty_rec.rationale)
        conf      = ai_result.get("confidence", "N/A")
        conf_color= {"HIGH":"#22c55e","MEDIUM":"#f59e0b","LOW":"#ef4444"}.get(conf,"#94a3b8")
        unit      = price_stats.get("unit", "")
        price_str = f"{current_price:,.0f} {unit}" if current_price else "—"
        action_str= ai_result.get("action", "")

        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown(f"""
<div class="rec-card {rec_class}">
  <div class="rec-action">{recommendation}</div>
  <div class="rec-headline">{headline}</div>
  {f'<div style="margin-top:12px;font-size:0.82rem;color:#475569;font-weight:500">→ {action_str}</div>' if action_str else ''}
</div>""", unsafe_allow_html=True)

        with col2:
            m1, m2 = st.columns(2)
            m1.metric("Signal Score", f"{agg_score:+.2f}")
            m2.metric("Confidence", conf, delta=None)
            m3, m4 = st.columns(2)
            m3.metric("Execute by", qty_rec.execute_by.strftime("%d %b"))
            m4.metric("Price now", price_str)
            m5, m6 = st.columns(2)
            m5.metric("Contract", qty_rec.contract_type)
            m6.metric("Review by", qty_rec.review_by.strftime("%d %b"))

        # ── Quantity recommendation ───────────────────────────────────────────
        st.markdown("<div style='font-size:1rem;font-weight:700;color:#1e293b;margin:8px 0 12px'>Quantity & Timing</div>",
                    unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3)
        pct  = int(qty_rec.buy_pct_of_quarter * 100)
        pct2 = int(qty_rec.hedge_pct_of_quarter * 100)
        pct3 = int(qty_rec.defer_pct_of_quarter * 100)
        vol  = f"<div style='font-size:0.8rem;color:#94a3b8;margin-top:2px'>{qty_rec.volume_tonnes:,} tonnes</div>" if qty_rec.volume_tonnes else ""
        vol2 = f"<div style='font-size:0.8rem;color:#94a3b8;margin-top:2px'>{qty_rec.hedge_volume_tonnes:,} tonnes</div>" if qty_rec.hedge_volume_tonnes else ""

        with q1:
            st.markdown(f"""
<div class="qty-card" style="border-top:4px solid #00b050">
  <div class="qty-pct" style="color:#00b050">{pct}%</div>
  {vol}
  <div class="qty-label">Buy now</div>
  <div class="qty-sub">Spot or short forward · this quarter</div>
</div>""", unsafe_allow_html=True)
        with q2:
            st.markdown(f"""
<div class="qty-card" style="border-top:4px solid #f59e0b">
  <div class="qty-pct" style="color:#f59e0b">{pct2}%</div>
  {vol2}
  <div class="qty-label">Hedge via {qty_rec.hedge_horizon_weeks}w forward</div>
  <div class="qty-sub">Lock in price · {qty_rec.contract_type}</div>
</div>""", unsafe_allow_html=True)
        with q3:
            st.markdown(f"""
<div class="qty-card" style="border-top:4px solid #7c3aed">
  <div class="qty-pct" style="color:#7c3aed">{pct3}%</div>
  <div class="qty-label">Defer</div>
  <div class="qty-sub">Review on {qty_rec.review_by.strftime('%d %b')}</div>
</div>""", unsafe_allow_html=True)

        if qty_rec.estimated_saving_pct and qty_rec.estimated_saving_pct > 0:
            st.info(f"⚡ Estimated cost avoidance of buying now vs waiting {(qty_rec.execute_by - date.today()).days} days: "
                    f"**+{qty_rec.estimated_saving_pct:.1f}%** price increase expected by execute-by date.")

        if cala_signals:
            score_delta = agg_score - base_score
            if abs(score_delta) > 0.03:
                direction_word = "raised" if score_delta > 0 else "lowered"
                rec_changed = base_rec != recommendation
                change_note = f" → recommendation **{direction_word} to {recommendation}**" if rec_changed else ""
                st.markdown(
                    f"<div style='background:#e8f4fd;border-left:4px solid #0070c0;padding:10px 14px;"
                    f"border-radius:6px;margin:8px 0;font-size:0.92rem'>"
                    f"🔷 <b>Cala Intelligence impact:</b> Market-only score {base_score:+.2f} → "
                    f"{agg_score:+.2f} after Cala knowledge signals{change_note}</div>",
                    unsafe_allow_html=True,
                )

        st.divider()

        # ── Price chart + Data source cards ──────────────────────────────────
        left, right = st.columns([3, 2])

        with left:
            st.subheader("Price Chart (12 months)")
            dates  = price_stats.get("dates", [])
            prices = price_stats.get("prices", [])
            if dates and prices:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=dates, y=prices, mode="lines",
                                         line=dict(color=rec_color, width=2),
                                         fill="tozeroy", fillcolor="rgba(0,0,0,0.04)",
                                         name=COMMODITY_CONFIG[commodity]["description"]))
                if len(prices) >= 20:
                    ma = pd.Series(prices).rolling(20).mean()
                    fig.add_trace(go.Scatter(x=dates, y=ma, mode="lines",
                                             line=dict(color="orange", width=1.5, dash="dot"),
                                             name="20-day MA"))
                fig.update_layout(height=320, margin=dict(l=0,r=0,t=20,b=0),
                                   yaxis_title=price_stats.get("unit",""),
                                   legend=dict(orientation="h", y=1.1),
                                   plot_bgcolor="white")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Price data unavailable.")

        with right:
            st.subheader("Data Sources")

            _icons = {"bullish":"🟢","bearish":"🔴","neutral":"⚪","warning":"🟡","opportunity":"🔵"}

            def _score_bar(score: float) -> str:
                """Mini HTML score bar: red←|→green centred at 0."""
                pct   = int(abs(score) * 50)
                color = "#00b050" if score >= 0 else "#c00000"
                side  = "left" if score < 0 else "right"
                return (
                    f"<div style='display:flex;align-items:center;gap:6px;margin:2px 0'>"
                    f"<div style='width:80px;height:7px;background:#eee;border-radius:4px;position:relative'>"
                    f"<div style='position:absolute;{side}:50%;width:{pct}px;height:7px;"
                    f"background:{color};border-radius:4px'></div></div>"
                    f"<span style='font-size:0.78rem;color:{color};font-weight:700'>{score:+.2f}</span>"
                    f"</div>"
                )

            def _source_card(icon, title, subtitle, sig_list):
                rows = "".join(
                    f"<div style='display:flex;justify-content:space-between;align-items:flex-start;"
                    f"padding:4px 0;border-bottom:1px solid #f0f0f0'>"
                    f"<div style='font-size:0.82rem'>{_icons.get(s.direction,'⚪')} <b>{s.name}</b><br>"
                    f"<span style='color:#666;font-size:0.76rem'>{s.label[:70]}</span></div>"
                    f"{_score_bar(s.score)}</div>"
                    for s in sig_list
                )
                return f"""
<div style='background:#f8f9fa;border:1px solid #e0e0e0;border-radius:10px;
            padding:14px 16px;margin-bottom:10px'>
  <div style='font-size:0.72rem;font-weight:700;color:#999;letter-spacing:0.8px;
              text-transform:uppercase;margin-bottom:2px'>{icon} {title}</div>
  <div style='font-size:0.8rem;color:#555;margin-bottom:8px'>{subtitle}</div>
  {rows}
</div>"""

            # ── Yahoo Finance card ────────────────────────────────────────────
            ticker  = COMMODITY_CONFIG[commodity]["ticker"]
            unit    = price_stats.get("unit", "")
            price_s = f"{current_price:,.0f} {unit}" if current_price else "N/A"
            yf_sigs = [s for s in signals if s.name not in ["COT — Managed Money"]]
            st.markdown(
                _source_card("📈", "Yahoo Finance",
                             f"{ticker} · {price_s} · Updated daily",
                             yf_sigs),
                unsafe_allow_html=True,
            )

            # ── CFTC card ─────────────────────────────────────────────────────
            cot_sigs = [s for s in signals if s.name == "COT — Managed Money"]
            cot_sub  = "No COT data for this commodity"
            if cot_data and "error" not in cot_data and cot_data.get("mm_net_pct") is not None:
                mm   = cot_data["mm_net_pct"]
                chg  = cot_data.get("mm_net_pct_change")
                date_s = cot_data.get("report_date", "N/A")
                cot_sub = (f"Report: {date_s} · MM net long: {mm:+.1f}%"
                           + (f" ({chg:+.1f}pp wk)" if chg else ""))
            st.markdown(
                _source_card("📋", "CFTC Commitments of Traders",
                             cot_sub, cot_sigs),
                unsafe_allow_html=True,
            )

            # ── Cala card ─────────────────────────────────────────────────────
            if cala_signals:
                from data.cala_signal_extractor import COMMODITY_QL_QUERIES
                ql_qs   = COMMODITY_QL_QUERIES.get(commodity, [])
                ql_text = " · ".join(f"<code>{q}</code>" for q in ql_qs)
                st.markdown(
                    _source_card("🔷", "Cala Knowledge Graph",
                                 f"Queries: {ql_text}",
                                 cala_signals),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='background:#f8f9fa;border:1px solid #e0e0e0;border-radius:10px;"
                    "padding:14px 16px;margin-bottom:10px;color:#999;font-size:0.85rem'>"
                    "🔷 <b>Cala Knowledge Graph</b><br>No signals returned (API may be slow)</div>",
                    unsafe_allow_html=True,
                )

        # ── Signal contribution bar chart ─────────────────────────────────────
        st.subheader("Signal Contributions to Score")
        total_w = sum(s.weight for s in all_signals) or 1
        contrib = [(s.name, s.score * s.weight / total_w,
                    "#0070c0" if s in cala_signals else "#555555") for s in all_signals]
        contrib.sort(key=lambda x: x[1])

        bar_fig = go.Figure()
        bar_fig.add_trace(go.Bar(
            x=[c[1] for c in contrib],
            y=[c[0] for c in contrib],
            orientation="h",
            marker_color=[("#00b050" if c[1] >= 0 else "#c00000") for c in contrib],
            marker_line_width=0,
            text=[f"{c[1]:+.3f}" for c in contrib],
            textposition="outside",
            textfont=dict(size=11),
        ))
        bar_fig.add_vline(x=0, line_width=1.5, line_color="#333")
        bar_fig.add_vrect(x0=0.40, x1=1.0,  fillcolor="#00b050", opacity=0.05, line_width=0)
        bar_fig.add_vrect(x0=0.15, x1=0.40, fillcolor="#ff8c00", opacity=0.05, line_width=0)
        bar_fig.add_vrect(x0=-0.10, x1=0.15,fillcolor="#0070c0", opacity=0.05, line_width=0)
        bar_fig.add_vrect(x0=-1.0, x1=-0.10,fillcolor="#7030a0", opacity=0.05, line_width=0)
        bar_fig.add_annotation(x=0.70, y=1.06, xref="x", yref="paper",
                               text="BUY NOW", showarrow=False,
                               font=dict(size=10, color="#00b050"))
        bar_fig.add_annotation(x=0.27, y=1.06, xref="x", yref="paper",
                               text="HEDGE", showarrow=False,
                               font=dict(size=10, color="#ff8c00"))
        bar_fig.add_annotation(x=0.025, y=1.06, xref="x", yref="paper",
                               text="MONITOR", showarrow=False,
                               font=dict(size=10, color="#0070c0"))
        bar_fig.add_annotation(x=-0.55, y=1.06, xref="x", yref="paper",
                               text="WAIT", showarrow=False,
                               font=dict(size=10, color="#7030a0"))
        bar_fig.update_layout(
            height=max(280, len(all_signals) * 32 + 60),
            margin=dict(l=0, r=60, t=40, b=0),
            xaxis=dict(title="Weighted contribution to aggregate score",
                       range=[-0.5, 0.6], zeroline=False, showgrid=True,
                       gridcolor="#f0f0f0"),
            yaxis=dict(tickfont=dict(size=11)),
            plot_bgcolor="white",
            showlegend=False,
        )
        st.plotly_chart(bar_fig, use_container_width=True)
        st.caption("Green = bullish (buy urgency) · Red = bearish (wait) · Shaded zones show recommendation thresholds · 🔷 Cala signals shown in blue labels above")

        st.divider()

        # ── Key drivers ───────────────────────────────────────────────────────
        drivers = ai_result.get("top_drivers", [])
        if drivers:
            st.subheader("Key Price Drivers (AI Analysis)")
            cols = st.columns(min(len(drivers), 3))
            for i, d in enumerate(drivers[:3]):
                with cols[i]:
                    icon = "🟢 Bullish" if d.get("direction") == "bullish" else "🔴 Bearish"
                    st.markdown(f"**{d.get('signal','')}**  \n{icon}  \n{d.get('explanation','')}")

        # ── Historical analogue + risk ────────────────────────────────────────
        col_h, col_r = st.columns(2)
        with col_h:
            analogue = ai_result.get("historical_analogue")
            if analogue:
                st.subheader("Historical Analogue")
                st.markdown(analogue)
        with col_r:
            risk = ai_result.get("risks")
            if risk:
                st.subheader("Key Risk")
                st.warning(risk)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Market Drivers (Commodity Impact Graph)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_graph:
    st.title(f"Market Impact Network — {commodity.capitalize()}")
    st.caption("What drives this commodity? Follow the chain from second-order macro factors to Damm's cost.")

    if not run_btn:
        st.info("Run the analysis first (click **🔍 Analyse** in the sidebar).")
    else:
        # Try to get entity graph from Cala
        cala_entities = []
        if cala.is_configured():
            with st.spinner("Fetching commodity relationships from Cala.ai..."):
                related = cala.get_related_commodities(commodity)
                cala_entities = related.get("entities", [])
                cala_summary  = related.get("summary", "")

        graph_data = get_graph_data(commodity, cala_entities if cala_entities else None)
        fig = build_impact_chart(commodity, graph_data)
        st.plotly_chart(fig, use_container_width=True)

        # Driver table
        drivers_df = pd.DataFrame([
            {
                "Driver": d["name"],
                "Impact": d["impact"].upper(),
                "Direction": d["direction"],
                "How it affects price": d.get("note", ""),
                "Source": "Cala.ai ✦" if d.get("cala_sourced") else "Curated",
            }
            for d in graph_data.get("drivers", [])
        ])
        st.subheader("Driver Details")
        st.dataframe(
            drivers_df.style.map(
                lambda v: "background-color:#ffeaea" if v == "STRONG"
                else ("background-color:#fff3e0" if v == "MEDIUM" else ""),
                subset=["Impact"]
            ),
            use_container_width=True, hide_index=True,
        )

        if cala_summary:
            with st.expander("Cala.ai narrative — commodity relationships", expanded=False):
                st.markdown(cala_summary)

        # Cross-commodity impact
        st.subheader("Cross-Commodity Dependencies")
        cross = {
            "aluminium": "⚡ Energy → 🔩 Aluminium (smelting cost)  ·  🇨🇳 China production → 🔩 Aluminium",
            "pet":       "🛢️ Crude Oil → 🔬 PTA/MEG → 🧴 PET  ·  🌍 Asian imports → EU PET price",
            "energy":    "⛽ LNG imports → ⚡ Energy  ·  🔩 Aluminium demand → ⚡ Energy",
            "barley":    "🌾 Wheat → 🌾 Barley (correlated grains)  ·  🌡️ Weather → 🌾 Barley harvest",
        }
        st.info(cross.get(commodity, ""))


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Cala Entities (Beta)   [rendered before Tab 3 to avoid st.stop() in dataset tab]
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cala:
    st.title(f"Cala Entity Graph — {commodity.capitalize()}")

    st.markdown("""
<div style="background:#fff3cd;border-left:5px solid #ff8c00;padding:14px 18px;border-radius:6px;margin-bottom:16px">
<b>🧪 Beta — Cala Entities API</b><br>
This tab uses the Cala <code>/v1/entities</code> endpoint to search for real entities in Cala's knowledge graph
and visualise the cluster of results.<br><br>
<b>Current limitation:</b> Cala's entity graph is currently a general business knowledge graph
(Products, Companies, Commodities). Price-driver relationships (macroeconomic factors, supply/demand signals,
futures data) are <b>not yet modelled as traversable graph edges</b>. The relationship POST endpoint returns HTTP 500
and numerical observations are unavailable. As the Cala entity graph matures, this view will become the
source-of-truth impact network.
</div>
""", unsafe_allow_html=True)

    if not cala.is_configured():
        st.error("Cala API key not configured. Add CALA_API_KEY to .env")
    else:
        run_entity = run_btn or st.button("🔍 Fetch Cala entities", key="cala_entity_btn")
        if run_entity:
            with st.spinner(f"Querying Cala /v1/entities for '{commodity}' cluster..."):
                cluster = cala.fetch_entity_cluster(commodity)

            entities    = cluster["entities"]
            api_gaps    = cluster["gaps"]

            if not entities:
                st.warning("No entities found via Cala entity search for this commodity.")
            else:
                st.success(f"Found **{len(entities)} entities** across related search terms.")

                fig_cala = build_cala_entity_graph(commodity, entities)
                st.plotly_chart(fig_cala, use_container_width=True)

                rows = []
                for e in entities:
                    props = e.get("properties", {})
                    rows.append({
                        "Name":          e["name"],
                        "Type":          e.get("entity_type", ""),
                        "Found via":     e.get("search_term", ""),
                        "Category":      props.get("category") or "—",
                        "Target market": (props.get("target_market") or "—")[:80],
                        "Description":   (props.get("description") or e.get("description") or "—")[:100],
                    })
                st.subheader("Entities returned by Cala")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            with st.expander("API limitations observed during this run", expanded=True):
                st.markdown("**What the Cala entity API could not provide:**")
                for gap in api_gaps:
                    st.markdown(f"- {gap}")
                st.markdown("""
**What we'd need for a full Cala-native price impact graph:**
- `MacroIndicator` entities (TTF gas, USD index, USDA reports) with `INFLUENCES` edges to commodities
- `PositioningMetric` entities (COT managed money) with directional relationships
- `Future` entities (LME 3-month) with price observation timeseries
- Traversable relationship graph: `Energy → DRIVES → Aluminium`, `Wheat → CORRELATES_WITH → Barley`
""")
        else:
            st.info("Click **🔍 Analyse** in the sidebar (or the button above) to query the Cala entity graph.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Dataset & Forecast
# ═══════════════════════════════════════════════════════════════════════════════
with tab_dataset:
    st.title("Dataset Upload & Barley Forecast")
    st.caption("Upload Damm internal price data → merge with external signals → re-run forecast")

    st.markdown('<div class="upload-step"><b>Step 1</b> — Upload your internal dataset (CSV or Excel)</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Damm internal barley prices or any commodity CSV",
        type=["csv", "xlsx"],
        help="Must have at least one date column and one numeric price column.",
    )

    if uploaded is None:
        st.info("Upload a CSV/Excel file to enable the merged forecast.")
        st.markdown("""
**Expected format:**
```
date,       price
2024-01-07, 195.5
2024-01-14, 196.0
...
```
Any column names work — we auto-detect the date and price columns.
        """)
    else:
        # ── Step 2 ────────────────────────────────────────────────────────────
        st.markdown('<div class="upload-step"><b>Step 2</b> — Column detection & preview</div>',
                    unsafe_allow_html=True)
        df_upload = None
        try:
            df_upload = pd.read_excel(uploaded) if uploaded.name.endswith(".xlsx") else pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read file: {e}")

        if df_upload is not None:
            date_col  = next((c for c in df_upload.columns if any(k in c.lower() for k in ["date","ds","week"])), None)
            price_col = next((c for c in df_upload.columns if any(k in c.lower() for k in ["price","value"]) or c.lower()=="y"), None)

            if not date_col or not price_col:
                all_cols  = list(df_upload.columns)
                date_col  = st.selectbox("Select date column",  all_cols, index=0)
                price_col = st.selectbox("Select price column", all_cols, index=min(1, len(all_cols)-1))

            col_info = st.columns(2)
            col_info[0].success(f"📅 Date column: **{date_col}**")
            col_info[1].success(f"💰 Price column: **{price_col}**")

            df_clean = None
            try:
                df_upload[date_col]  = pd.to_datetime(df_upload[date_col])
                df_upload[price_col] = pd.to_numeric(df_upload[price_col], errors="coerce")
                df_clean = df_upload[[date_col, price_col]].dropna().rename(
                    columns={date_col: "ds", price_col: "internal_price"}
                ).sort_values("ds").reset_index(drop=True)
            except Exception as e:
                st.error(f"Could not parse columns: {e}")

            if df_clean is not None:
                st.dataframe(df_clean.head(10), use_container_width=True)
                st.caption(f"{len(df_clean)} rows · {df_clean['ds'].min().date()} → {df_clean['ds'].max().date()}")

                # ── Step 3 ────────────────────────────────────────────────────
                st.markdown('<div class="upload-step"><b>Step 3</b> — Merge with public barley market data</div>',
                            unsafe_allow_html=True)

                barley_path = ROOT / "data" / "data" / "ordi_train_public.csv"
                if not barley_path.exists():
                    st.warning("Public barley dataset not found. Unzip `ordi_hackathon_data.zip` to `data/`.")
                else:
                    df_public = pd.read_csv(barley_path, parse_dates=["ds"])[["ds","y"]].rename(columns={"y":"market_price"})
                    df_merged = pd.merge_asof(
                        df_clean.sort_values("ds"),
                        df_public.sort_values("ds"),
                        on="ds", direction="nearest", tolerance=pd.Timedelta("7 days"),
                    )
                    df_merged["spread"]      = df_merged["internal_price"] - df_merged["market_price"]
                    df_merged["opportunity"] = df_merged["spread"] < -2

                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(x=df_merged["ds"], y=df_merged["market_price"],
                                               mode="lines", name="Market price", line=dict(color="gray", dash="dot")))
                    fig2.add_trace(go.Scatter(x=df_merged["ds"], y=df_merged["internal_price"],
                                               mode="lines+markers", name="Damm internal price",
                                               line=dict(color="#0070c0", width=2)))
                    opps = df_merged[df_merged["opportunity"]]
                    if not opps.empty:
                        fig2.add_trace(go.Scatter(x=opps["ds"], y=opps["internal_price"],
                                                   mode="markers", name="Buy opportunity",
                                                   marker=dict(color="#00b050", size=10, symbol="star")))
                    fig2.update_layout(height=320, margin=dict(l=0,r=0,t=30,b=0),
                                        title="Internal price vs Market price",
                                        plot_bgcolor="white", legend=dict(orientation="h", y=1.1))
                    st.plotly_chart(fig2, use_container_width=True)

                    spread_mean = df_merged["spread"].mean()
                    n_opps      = df_merged["opportunity"].sum()
                    m1, m2, m3  = st.columns(3)
                    m1.metric("Avg spread (internal - market)", f"{spread_mean:+.2f}")
                    m2.metric("Buy opportunity windows", int(n_opps))
                    m3.metric("Data overlap", f"{len(df_merged)} weeks")

                    if spread_mean < 0:
                        st.success(f"✅ Your contracted price is on average **{abs(spread_mean):.1f} below market** — "
                                   "price advantage. Use this to time larger forward buys.")
                    else:
                        st.warning(f"⚠️ Contracted price **{spread_mean:.1f} above market** — "
                                   "explore spot buying or renegotiating contracts.")

                    # ── Step 4 ────────────────────────────────────────────────
                    st.markdown('<div class="upload-step"><b>Step 4</b> — Re-run barley forecast with merged data</div>',
                                unsafe_allow_html=True)

                    if st.button("Run forecast on merged data", type="primary"):
                        sys.path.insert(0, str(ROOT / "forecast"))
                        from fit_predict import fit_predict as barley_fit_predict

                        df_fi = df_merged[["ds"]].copy()
                        df_fi["y"]     = df_merged["internal_price"].fillna(df_merged["market_price"])
                        df_fi["covid"] = 0
                        df_fi = df_fi.dropna().sort_values("ds").reset_index(drop=True)

                        with st.spinner("Training on merged dataset..."):
                            preds = barley_fit_predict(df_fi, horizon=26)

                        fwd_dates = [df_fi["ds"].max() + pd.Timedelta("7 days") * i for i in range(1, 27)]
                        slope     = (preds[-1] - preds[0]) / 25
                        direction = "📈 rising" if slope > 0.3 else ("📉 falling" if slope < -0.3 else "➡️ flat")

                        fig3 = go.Figure()
                        fig3.add_trace(go.Scatter(x=df_fi["ds"].tail(52), y=df_fi["y"].tail(52),
                                                   mode="lines", name="Historical (merged)", line=dict(color="#0070c0")))
                        fig3.add_trace(go.Scatter(x=fwd_dates, y=preds, mode="lines+markers",
                                                   name="26-week forecast",
                                                   line=dict(color="#ff8c00", width=2.5, dash="dot")))
                        fig3.update_layout(height=320, margin=dict(l=0,r=0,t=30,b=0),
                                            title=f"Barley forecast — trend: {direction} ({slope:+.2f}/week)",
                                            plot_bgcolor="white", legend=dict(orientation="h", y=1.1))
                        st.plotly_chart(fig3, use_container_width=True)

                        f1, f2, f3, f4 = st.columns(4)
                        f1.metric("Forecast start", f"{preds[0]:.1f}")
                        f2.metric("Forecast end (26w)", f"{preds[-1]:.1f}")
                        f3.metric("26w change", f"{preds[-1]-preds[0]:+.1f}")
                        f4.metric("Weekly slope", f"{slope:+.2f}/week")
