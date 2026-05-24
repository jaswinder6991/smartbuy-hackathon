"""
Commodity impact graph.
Shows what drives each commodity price — radial network visualisation.
Tries Cala entity relationships first, falls back to curated knowledge graph.
"""
from __future__ import annotations
import math
import numpy as np
import plotly.graph_objects as go


# ── Curated impact graph (fallback + enrichment baseline) ────────────────────

IMPACT_GRAPH: dict[str, dict] = {
    "aluminium": {
        "drivers": [
            {"name": "Energy (Electricity/Gas)", "impact": "strong",  "direction": "upstream",
             "note": "Energy = ~40% of production cost. TTF gas ↑ → aluminium ↑"},
            {"name": "Chinese Production",        "impact": "strong",  "direction": "upstream",
             "note": "China = 60% of global output. Smelter cuts → supply shock"},
            {"name": "LME Inventory Levels",      "impact": "strong",  "direction": "upstream",
             "note": "Low warehouse stocks → backwardation → buy pressure"},
            {"name": "USD / EUR Rate",            "impact": "medium",  "direction": "upstream",
             "note": "Aluminium priced in USD. Stronger USD → higher EUR cost for Damm"},
            {"name": "US Tariffs / Trade Policy", "impact": "medium",  "direction": "upstream",
             "note": "Section 232 tariffs disrupt global flows"},
            {"name": "Bauxite / Alumina Supply",  "impact": "weak",    "direction": "upstream",
             "note": "Guinea disruptions affect raw material access"},
        ],
        "downstream": [
            {"name": "Beverage Cans (Damm)",  "note": "Primary packaging material"},
            {"name": "Auto Industry",         "note": "Lightweight vehicle demand"},
            {"name": "Construction",          "note": "Structural aluminium demand"},
        ],
        "second_order": {
            "Energy (Electricity/Gas)": [
                {"name": "Coal Prices",        "impact": "strong"},
                {"name": "Carbon Credits (ETS)", "impact": "medium"},
                {"name": "Gas Storage (EU)",   "impact": "strong"},
            ],
            "Chinese Production": [
                {"name": "China Coal Supply",  "impact": "strong"},
                {"name": "Yunnan Hydro Power", "impact": "medium"},
                {"name": "China Stimulus",     "impact": "medium"},
            ],
        },
    },
    "barley": {
        "drivers": [
            {"name": "EU Weather / Harvest",   "impact": "strong",  "direction": "upstream",
             "note": "France, Germany, Spain = top EU barley producers. Drought → price spike"},
            {"name": "Wheat Prices",           "impact": "strong",  "direction": "upstream",
             "note": "Highly correlated grain. Ukrainian war disruptions cascade to barley"},
            {"name": "EUR / USD Rate",         "impact": "medium",  "direction": "upstream",
             "note": "Export competitiveness vs Black Sea origin"},
            {"name": "Feed vs Malting Demand", "impact": "medium",  "direction": "upstream",
             "note": "Animal feed competes with malting barley — affects premium"},
            {"name": "Black Sea Exports",      "impact": "medium",  "direction": "upstream",
             "note": "Ukraine + Russia = major exporters. Conflict = supply risk"},
            {"name": "Freight / Logistics",    "impact": "weak",    "direction": "upstream",
             "note": "Baltic Dry Index affects import cost"},
        ],
        "downstream": [
            {"name": "Malt Production (Damm)", "note": "Core brewing ingredient"},
            {"name": "Animal Feed Industry",   "note": "Largest consumer globally"},
            {"name": "Whisky / Spirits",       "note": "Malting barley premium demand"},
        ],
        "second_order": {
            "EU Weather / Harvest": [
                {"name": "La Niña / El Niño",  "impact": "strong"},
                {"name": "Palmer Drought Index","impact": "strong"},
                {"name": "Frost / Late Spring", "impact": "medium"},
            ],
            "Wheat Prices": [
                {"name": "Ukraine War",        "impact": "strong"},
                {"name": "USDA WASDE Report",  "impact": "strong"},
                {"name": "Indian Export Ban",  "impact": "medium"},
            ],
        },
    },
    "energy": {
        "drivers": [
            {"name": "TTF Natural Gas Spot",   "impact": "strong",  "direction": "upstream",
             "note": "European gas benchmark. Drives electricity & industrial energy cost"},
            {"name": "LNG Import Flows",       "impact": "strong",  "direction": "upstream",
             "note": "US LNG exports fill Russian supply gap"},
            {"name": "EU Gas Storage Fill %",  "impact": "strong",  "direction": "upstream",
             "note": "Low storage heading into winter → price spike"},
            {"name": "Coal (ARA)",             "impact": "medium",  "direction": "upstream",
             "note": "Competing fuel for power generation"},
            {"name": "Carbon Credits (EU ETS)", "impact": "medium",  "direction": "upstream",
             "note": "Higher carbon price raises gas-fired power cost"},
            {"name": "Renewable Output",       "impact": "medium",  "direction": "upstream",
             "note": "Wind/solar displaces gas — reduces spot price"},
        ],
        "downstream": [
            {"name": "Industrial Production",  "note": "Energy-intensive manufacturing"},
            {"name": "Aluminium Smelting",     "note": "40% of production cost is energy"},
            {"name": "Brewing (Damm)",         "note": "Kilning, fermentation, refrigeration"},
        ],
        "second_order": {
            "TTF Natural Gas Spot": [
                {"name": "Russia Pipeline Gas", "impact": "strong"},
                {"name": "Norwegian Supply",    "impact": "strong"},
                {"name": "Asian LNG Demand",    "impact": "medium"},
            ],
            "EU Gas Storage Fill %": [
                {"name": "Winter Temperature",  "impact": "strong"},
                {"name": "Industrial Demand",   "impact": "medium"},
            ],
        },
    },
    "pet": {
        "drivers": [
            {"name": "Crude Oil (Brent)",      "impact": "strong",  "direction": "upstream",
             "note": "PET is petrochemical-derived. Oil ↑ = feedstock cost ↑"},
            {"name": "PTA Prices",             "impact": "strong",  "direction": "upstream",
             "note": "Purified Terephthalic Acid — direct PET feedstock"},
            {"name": "MEG Prices",             "impact": "strong",  "direction": "upstream",
             "note": "Monoethylene Glycol — direct PET feedstock"},
            {"name": "Asian Imports (CN/TR)",  "impact": "medium",  "direction": "upstream",
             "note": "Chinese + Turkish capacity creates price competition in EU"},
            {"name": "EU rPET Regulation",     "impact": "medium",  "direction": "upstream",
             "note": "Mandatory recycled content drives rPET premium"},
            {"name": "USD / EUR Rate",         "impact": "medium",  "direction": "upstream",
             "note": "PET globally traded in USD"},
        ],
        "downstream": [
            {"name": "Beverage Bottles (Damm)", "note": "Primary PET application"},
            {"name": "Food Packaging",          "note": "FMCG packaging demand"},
            {"name": "Textile / Fibre",         "note": "Polyester fibre demand"},
        ],
        "second_order": {
            "Crude Oil (Brent)": [
                {"name": "OPEC+ Production",   "impact": "strong"},
                {"name": "Geopolitics (ME)",   "impact": "strong"},
                {"name": "USD Strength",       "impact": "medium"},
            ],
            "PTA Prices": [
                {"name": "Paraxylene (PX)",    "impact": "strong"},
                {"name": "Chinese PX Capacity","impact": "medium"},
            ],
        },
    },
}


def get_graph_data(commodity: str, cala_entities: list[dict] | None = None) -> dict:
    """
    Return the full graph data for a commodity.
    Merges curated data with any entities returned by Cala.
    """
    base = IMPACT_GRAPH.get(commodity, {})
    drivers = list(base.get("drivers", []))
    downstream = list(base.get("downstream", []))
    second_order = dict(base.get("second_order", {}))

    # Enrich with Cala entities if available
    if cala_entities:
        known_names = {d["name"].lower() for d in drivers}
        for ent in cala_entities:
            ename = ent.get("name", "")
            etype = ent.get("entity_type", "")
            if ename.lower() not in known_names and etype in [
                "Commodity", "MacroIndicator", "Future", "PositioningMetric"
            ]:
                drivers.append({
                    "name": ename,
                    "impact": "medium",
                    "direction": "upstream",
                    "note": f"Related entity identified by Cala.ai ({etype})",
                    "cala_sourced": True,
                })

    return {"drivers": drivers, "downstream": downstream, "second_order": second_order}


def build_impact_chart(commodity: str, graph_data: dict) -> go.Figure:
    """
    Radial network chart.
    Center: selected commodity
    Ring 1: direct upstream drivers (impact-weighted)
    Ring 2: second-order upstream drivers
    Bottom: downstream uses
    """
    drivers    = graph_data.get("drivers", [])
    downstream = graph_data.get("downstream", [])
    second_ord = graph_data.get("second_order", {})

    impact_color = {"strong": "#c00000", "medium": "#ff8c00", "weak": "#0070c0"}
    impact_size  = {"strong": 22, "medium": 18, "weak": 14}

    node_x, node_y, node_text, node_color, node_size, node_hover = [], [], [], [], [], []
    edge_x, edge_y = [], []

    # Centre node
    cx, cy = 0.5, 0.5
    node_x.append(cx); node_y.append(cy)
    node_text.append(commodity.capitalize())
    node_color.append("#1a1a2e")
    node_size.append(30)
    node_hover.append(f"<b>{commodity.capitalize()}</b><br>Selected commodity")

    # Ring 1 — upstream drivers
    n = len(drivers)
    r1 = 0.30
    for i, d in enumerate(drivers):
        angle = math.pi / 2 + 2 * math.pi * i / n   # start at top
        x = cx + r1 * math.cos(angle)
        y = cy + r1 * math.sin(angle)
        color = impact_color.get(d["impact"], "#666")
        size  = impact_size.get(d["impact"], 14)
        node_x.append(x); node_y.append(y)
        node_text.append(d["name"])
        node_color.append(color)
        node_size.append(size)
        cala_badge = " ✦ Cala" if d.get("cala_sourced") else ""
        node_hover.append(
            f"<b>{d['name']}</b><br>"
            f"Impact: <b>{d['impact'].upper()}</b><br>"
            f"{d.get('note','')}{cala_badge}"
        )
        # Edge: driver → commodity
        edge_x += [x, cx, None]
        edge_y += [y, cy, None]

        # Ring 2 — second-order
        so = second_ord.get(d["name"], [])
        n2 = len(so)
        r2 = 0.18
        for j, s in enumerate(so):
            angle2 = angle + (j - (n2 - 1) / 2) * 0.45
            x2 = x + r2 * math.cos(angle2)
            y2 = y + r2 * math.sin(angle2)
            # Keep in [0.02, 0.98] bounds
            x2 = max(0.02, min(0.98, x2))
            y2 = max(0.02, min(0.98, y2))
            node_x.append(x2); node_y.append(y2)
            node_text.append(s["name"])
            node_color.append(impact_color.get(s.get("impact","weak"), "#999"))
            node_size.append(11)
            node_hover.append(f"<b>{s['name']}</b><br>Drives: {d['name']}<br>Impact: {s.get('impact','medium')}")
            edge_x += [x2, x, None]
            edge_y += [y2, y, None]

    # Downstream nodes (bottom arc)
    nd = len(downstream)
    r3 = 0.28
    for i, d in enumerate(downstream):
        angle = -math.pi / 2 + math.pi * (i - (nd - 1) / 2) / max(nd, 2) * 1.2
        x = cx + r3 * math.cos(angle)
        y = cy + r3 * math.sin(angle)
        node_x.append(x); node_y.append(y)
        node_text.append(d["name"])
        node_color.append("#00b050")
        node_size.append(14)
        node_hover.append(f"<b>{d['name']}</b><br>{d.get('note','Downstream use')}")
        edge_x += [cx, x, None]
        edge_y += [cy, y, None]

    fig = go.Figure()

    # Edges
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(color="rgba(100,100,100,0.25)", width=1.5),
        hoverinfo="skip",
        showlegend=False,
    ))

    # Nodes
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(
            color=node_color,
            size=node_size,
            line=dict(color="white", width=1.5),
        ),
        text=node_text,
        textposition="top center",
        textfont=dict(size=9),
        hovertext=node_hover,
        hoverinfo="text",
        showlegend=False,
    ))

    # Legend annotations
    for label, color in [("Strong driver", "#c00000"), ("Medium driver", "#ff8c00"),
                         ("Weak driver", "#0070c0"), ("Downstream", "#00b050")]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(color=color, size=10),
            name=label,
            showlegend=True,
        ))

    fig.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(visible=False, range=[-0.05, 1.05]),
        yaxis=dict(visible=False, range=[-0.05, 1.05]),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.5, xanchor="center"),
        title=dict(
            text=f"<b>{commodity.capitalize()} Price Impact Network</b>   "
                 f"<span style='font-size:11px;color:gray'>Red = strong driver · Orange = medium · Blue = weak · "
                 f"Green = downstream</span>",
            x=0.5, font=dict(size=14),
        ),
    )
    return fig


def build_cala_entity_graph(commodity: str, entities: list[dict]) -> go.Figure:
    """
    Visualise raw Cala entity search results as a cluster graph.
    Center = commodity, surrounding nodes = entities Cala returned.
    """
    type_color = {
        "Commodity":       "#c00000",
        "Product":         "#0070c0",
        "Company":         "#00b050",
        "Organization":    "#7030a0",
        "MacroIndicator":  "#ff8c00",
        "Future":          "#ff8c00",
        "Plant":           "#008080",
        "Person":          "#999999",
    }

    node_x, node_y, node_text, node_color, node_size, node_hover = [], [], [], [], [], []
    edge_x, edge_y = [], []

    cx, cy = 0.5, 0.5
    # Centre node
    node_x.append(cx); node_y.append(cy)
    node_text.append(commodity.capitalize())
    node_color.append("#1a1a2e")
    node_size.append(28)
    node_hover.append(f"<b>{commodity.capitalize()}</b><br>Selected commodity (Cala entity lookup)")

    n = max(len(entities), 1)
    r = 0.35
    for i, e in enumerate(entities):
        angle = math.pi / 2 + 2 * math.pi * i / n
        x = cx + r * math.cos(angle)
        y = cy + r * math.sin(angle)
        x = max(0.03, min(0.97, x))
        y = max(0.03, min(0.97, y))

        etype = e.get("entity_type", "Product")
        color = type_color.get(etype, "#888888")
        props = e.get("properties", {})
        cat   = props.get("category") or ""
        desc  = props.get("description") or e.get("description") or ""
        term  = e.get("search_term", "")

        hover = (
            f"<b>{e['name']}</b><br>"
            f"Type: {etype}<br>"
            f"Found via: '{term}' search<br>"
            + (f"Category: {cat}<br>" if cat else "")
            + (f"{desc[:120]}" if desc else "")
        )

        node_x.append(x); node_y.append(y)
        node_text.append(e["name"][:22] + ("…" if len(e["name"]) > 22 else ""))
        node_color.append(color)
        node_size.append(16)
        node_hover.append(hover)
        edge_x += [cx, x, None]
        edge_y += [cy, y, None]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(color="rgba(100,100,100,0.2)", width=1.2),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        marker=dict(color=node_color, size=node_size, line=dict(color="white", width=1.5)),
        text=node_text, textposition="top center", textfont=dict(size=9),
        hovertext=node_hover, hoverinfo="text", showlegend=False,
    ))
    # Legend per entity type seen
    seen_types = {e.get("entity_type", "Product") for e in entities}
    for etype in sorted(seen_types):
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(color=type_color.get(etype, "#888"), size=10),
            name=etype, showlegend=True,
        ))

    fig.update_layout(
        height=500,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(visible=False, range=[-0.05, 1.05]),
        yaxis=dict(visible=False, range=[-0.05, 1.05]),
        plot_bgcolor="#fafafa",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.5, xanchor="center"),
        title=dict(
            text=f"<b>Cala Entity Cluster — {commodity.capitalize()}</b>   "
                 f"<span style='font-size:10px;color:#888'>Entities returned by Cala /v1/entities search</span>",
            x=0.5, font=dict(size=13),
        ),
    )
    return fig
