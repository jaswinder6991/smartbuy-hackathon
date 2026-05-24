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
.rec-card { padding: 20px 28px; border-radius: 12px; margin-bottom: 16px; }
.rec-buy     { background: #e6f4ea; border-left: 6px solid #00b050; }
.rec-hedge   { background: #fff3e0; border-left: 6px solid #ff8c00; }
.rec-monitor { background: #e3f2fd; border-left: 6px solid #0070c0; }
.rec-wait    { background: #f3e5f5; border-left: 6px solid #7030a0; }
.rec-title   { font-size: 2rem; font-weight: 800; letter-spacing: 1px; }
.qty-card    { background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px;
               padding: 16px 20px; margin-bottom: 12px; }
.upload-step { background: #e8f4f8; border-left: 4px solid #0070c0;
               padding: 10px 16px; border-radius: 4px; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("SmartBuy")
    st.caption("Procurement Intelligence — Damm Hackathon")
    st.divider()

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

    st.divider()
    st.subheader("Your volume (optional)")
    annual_volume = st.number_input(
        "Annual volume (tonnes)",
        min_value=0, max_value=1_000_000, value=0, step=1000,
        help="Enter your annual procurement volume to get quantity-specific recommendations.",
    )
    annual_volume = annual_volume if annual_volume > 0 else None

    st.divider()
    st.subheader("API status")
    llm_ok  = bool(os.getenv("OPENROUTER_API_KEY"))
    cala_ok = bool(os.getenv("CALA_API_KEY"))
    st.write("🤖 AI (OpenRouter/OpenAI):", "✅" if llm_ok  else "❌ Missing")
    st.write("📡 Cala.ai:",                "✅" if cala_ok else "⚠️ Optional")

    run_btn = st.button("🔍 Analyse", type="primary", use_container_width=True)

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
with tab_signal:
    st.title(f"SmartBuy — {commodity.capitalize()}")
    st.caption("Buy · Wait · Hedge · Monitor — powered by live market signals + AI")

    if not run_btn:
        st.info("Select a raw material and click **🔍 Analyse** to run the full pipeline.")
        st.markdown("""
**Pipeline:**
1. Live price data (yfinance) → momentum, volatility, 52-week range
2. CFTC Commitments of Traders → "smart money" hedge fund positioning
3. Cala.ai Knowledge API → recent news, market intelligence
4. Signal scoring → weighted aggregate score
5. AI recommendation → BUY / WAIT / HEDGE / MONITOR + quantity + timing
        """)
    else:
        with st.status("Running analysis pipeline...", expanded=True) as status:
            st.write("📈 Fetching market price data...")
            market_data = fetch_all_data(commodity)

            st.write("📋 Fetching CFTC COT (smart money positioning)...")
            cot_data = fetch_cot(commodity)

            st.write("📰 Fetching Cala.ai market intelligence...")
            cala_news = cala.get_commodity_news(commodity) if cala.is_configured() else None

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

        col1, col2, col3, col4 = st.columns([2.5, 1, 1, 1])
        with col1:
            headline = ai_result.get("headline", qty_rec.rationale)
            st.markdown(f"""
<div class="rec-card {rec_class}">
  <div class="rec-title">{recommendation}</div>
  <div style="font-size:1.05rem; margin-top:6px; color:#333">{headline}</div>
</div>""", unsafe_allow_html=True)
        with col2:
            st.metric("Signal Score", f"{agg_score:+.2f}")
            conf = ai_result.get("confidence", "N/A")
            icon = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(conf, "⚪")
            st.metric("Confidence", f"{icon} {conf}")
        with col3:
            st.metric("Execute by", qty_rec.execute_by.strftime("%d %b"))
            st.metric("Review by",  qty_rec.review_by.strftime("%d %b"))
        with col4:
            st.metric("Contract", qty_rec.contract_type)
            if current_price:
                unit = price_stats.get('unit', '')
                st.metric("Price now", f"{current_price:,.0f} {unit}")

        # ── Quantity recommendation ───────────────────────────────────────────
        st.subheader("Quantity & Timing")
        q1, q2, q3 = st.columns(3)
        with q1:
            pct = int(qty_rec.buy_pct_of_quarter * 100)
            vol = f" ({qty_rec.volume_tonnes:,} t)" if qty_rec.volume_tonnes else ""
            st.markdown(f"""<div class="qty-card">
<div style="font-size:1.6rem;font-weight:800;color:#00b050">{pct}%{vol}</div>
<div style="color:#555;font-size:0.9rem">Buy <b>now</b> (spot or short forward)</div>
<div style="color:#888;font-size:0.82rem;margin-top:4px">of next quarter's volume</div>
</div>""", unsafe_allow_html=True)
        with q2:
            pct2 = int(qty_rec.hedge_pct_of_quarter * 100)
            vol2 = f" ({qty_rec.hedge_volume_tonnes:,} t)" if qty_rec.hedge_volume_tonnes else ""
            st.markdown(f"""<div class="qty-card">
<div style="font-size:1.6rem;font-weight:800;color:#ff8c00">{pct2}%{vol2}</div>
<div style="color:#555;font-size:0.9rem">Hedge via <b>{qty_rec.hedge_horizon_weeks}w forward</b></div>
<div style="color:#888;font-size:0.82rem;margin-top:4px">of next quarter's volume</div>
</div>""", unsafe_allow_html=True)
        with q3:
            pct3 = int(qty_rec.defer_pct_of_quarter * 100)
            st.markdown(f"""<div class="qty-card">
<div style="font-size:1.6rem;font-weight:800;color:#7030a0">{pct3}%</div>
<div style="color:#555;font-size:0.9rem">Defer — review on <b>{qty_rec.review_by.strftime('%d %b')}</b></div>
<div style="color:#888;font-size:0.82rem;margin-top:4px">of next quarter's volume</div>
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

        # ── Price chart + signal dashboard ───────────────────────────────────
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
                fig.update_layout(height=300, margin=dict(l=0,r=0,t=20,b=0),
                                   yaxis_title=price_stats.get("unit",""),
                                   legend=dict(orientation="h", y=1.1),
                                   plot_bgcolor="white")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Price data unavailable.")

        with right:
            st.subheader("Signal Dashboard")
            icons = {"bullish":"🟢","bearish":"🔴","neutral":"⚪","warning":"🟡","opportunity":"🔵"}
            st.caption("Market signals")
            for sig in signals:
                st.markdown(f"{icons.get(sig.direction,'⚪')} **{sig.name}**  \n{sig.label}")
            if cala_signals:
                st.markdown("---")
                st.caption("🔷 Cala knowledge graph signals")
                for sig in cala_signals:
                    st.markdown(f"{icons.get(sig.direction,'⚪')} **{sig.name}**  \n{sig.label}")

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

        # ── COT detail ────────────────────────────────────────────────────────
        if cot_data and "error" not in cot_data and cot_data.get("mm_net_pct") is not None:
            with st.expander("COT — Smart Money Positioning (CFTC)", expanded=False):
                st.caption(f"CFTC Disaggregated Futures · Report date: {cot_data.get('report_date','N/A')}")
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("MM Net Long %", f"{cot_data['mm_net_pct']:+.1f}%")
                c2.metric("Week Change", f"{cot_data.get('mm_net_pct_change',0):+.1f}pp" if cot_data.get('mm_net_pct_change') else "N/A")
                c3.metric("MM Long",  f"{cot_data['mm_long']:,}")
                c4.metric("MM Short", f"{cot_data['mm_short']:,}")

        if cala_news:
            with st.expander("Cala.ai Market Intelligence", expanded=False):
                st.markdown(cala_news)

        with st.expander("Data Sources", expanded=False):
            src = [
                {"Source":"yfinance","Data":f"{COMMODITY_CONFIG[commodity]['ticker']} futures","Frequency":"Daily","How used":"Price signals"},
                {"Source":"CFTC COT","Data":"Managed money net positions","Frequency":"Weekly","How used":"Smart money signal"},
                {"Source":"Cala.ai","Data":"Knowledge graph query (supply, demand, geo risk, market structure)","Frequency":"Real-time","How used":"4 intelligence signals directly in recommendation engine"},
                {"Source":"OpenAI gpt-4o-mini","Data":"Signal classification from Cala structured data","Frequency":"On demand","How used":"Converts Cala knowledge results into scored signals"},
                {"Source":"OpenAI gpt-4o","Data":"LLM reasoning over all signals","Frequency":"On demand","How used":"Natural language recommendation + historical analogue"},
            ]
            st.dataframe(pd.DataFrame(src), use_container_width=True, hide_index=True)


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
