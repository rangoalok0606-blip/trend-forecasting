"""
Trend Extrapolation Forecasting Tool v3 — Agentic AI Demo
--------------------------------------------------------
Market Forecasting project. Professional "command console" UI:
dark control-panel sidebar + light analyst-report canvas.

Pipeline:
  Data Retrieval Agent -> blends up to 4 sources into a Composite Trend
                           Index (Google Trends, Wikipedia, GDELT news,
                           Reddit conversation volume), degrading
                           gracefully if any source fails.
  Forecasting Agent     -> back-tests 5 trend models, auto-selects the
                            best fit, extrapolates forward, scores
                            forecast confidence, writes commentary.

Run locally:      streamlit run app.py
Deploy:            push to GitHub -> share.streamlit.io -> New app -> app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from core import DataRetrievalAgent, ForecastingAgent
import taxonomy

st.set_page_config(page_title="TrendPulse | Trend Extrapolation Forecasting", page_icon="📡", layout="wide")

SOURCE_LABELS = {
    "google_trends": "Google Trends",
    "wikipedia": "Wikipedia",
    "gdelt_news": "GDELT News",
    "reddit": "Reddit",
}
SOURCE_SUBLABELS = {
    "google_trends": "Search interest",
    "wikipedia": "Article attention",
    "gdelt_news": "Media volume",
    "reddit": "Social conversation",
}
SOURCE_COLORS = {
    "google_trends": "#4F46E5",
    "wikipedia": "#0D9488",
    "gdelt_news": "#A855F7",
    "reddit": "#F97316",
}
STATUS_TEXT = {"live": "LIVE", "unavailable": "UNAVAILABLE", "skipped": "SKIPPED"}
STATUS_CLASS = {"live": "badge-live", "unavailable": "badge-down", "skipped": "badge-skip"}

# ---------------------------------------------------------------- design system (CSS)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --ink: #0B1120;
    --paper: #F8FAFC;
    --slate: #475569;
    --indigo: #4F46E5;
    --amber: #F59E0B;
    --teal: #0D9488;
    --border: #E2E8F0;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--paper); }

/* ---- Sidebar: dark control console ---- */
section[data-testid="stSidebar"] {
    background: var(--ink);
    border-right: 1px solid #1E293B;
}
section[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stCheckbox label,
section[data-testid="stSidebar"] .stTextInput label {
    font-family: 'Inter', sans-serif; font-weight: 500; font-size: 0.78rem;
    letter-spacing: 0.03em; text-transform: uppercase; color: #94A3B8 !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] input {
    background: #151E32 !important; border: 1px solid #263349 !important; border-radius: 6px !important;
}
section[data-testid="stSidebar"] .stButton button {
    background: var(--indigo) !important; color: #FFFFFF !important; border: none !important;
    border-radius: 6px !important; font-weight: 600 !important; letter-spacing: 0.02em;
    text-transform: uppercase; font-size: 0.82rem; padding: 0.6rem 0 !important;
}
section[data-testid="stSidebar"] .stButton button:hover { background: #4338CA !important; }
section[data-testid="stSidebar"] hr { border-color: #1E293B; }

.sidebar-brand {
    font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.35rem;
    color: #FFFFFF !important; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px;
}
.sidebar-brand .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--teal);
    box-shadow: 0 0 8px var(--teal); display: inline-block; }
.sidebar-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: #64748B !important;
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: -6px; }
.sidebar-section-label { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #4F46E5 !important;
    letter-spacing: 0.08em; text-transform: uppercase; margin: 1.1rem 0 0.3rem 0; border-top: 1px solid #1E293B;
    padding-top: 0.9rem; }

/* ---- Main canvas ---- */
.block-container { padding-top: 5.5rem; max-width: 1200px; }
header[data-testid="stHeader"] { background: rgba(248,250,252,0.85); backdrop-filter: blur(6px); }

.report-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--indigo);
    letter-spacing: 0.1em; text-transform: uppercase; font-weight: 600; margin-bottom: 0.2rem; }
.report-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 2.6rem;
    color: var(--ink); letter-spacing: -0.02em; line-height: 1.05; margin-bottom: 0.4rem; }
.report-subtitle { font-family: 'Inter', sans-serif; color: var(--slate); font-size: 0.95rem; max-width: 640px; }

/* KPI cards */
.kpi-row { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 1.6rem 0 1.2rem 0; }
.kpi-card { background: #FFFFFF; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04); }
.kpi-label { font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; color: var(--slate);
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
.kpi-value { font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 1.5rem; color: var(--ink); }
.kpi-value.positive { color: var(--teal); }
.kpi-value.negative { color: #DC2626; }
.kpi-sub { font-family: 'Inter', sans-serif; font-size: 0.72rem; color: var(--slate); margin-top: 2px; }

/* confidence signal bars */
.signal-bars { display: flex; align-items: flex-end; gap: 3px; height: 20px; margin-top: 4px; }
.signal-bars .bar { width: 5px; border-radius: 1px; background: #E2E8F0; }
.signal-bars .bar.filled { background: var(--teal); }
.signal-bars .bar:nth-child(1) { height: 6px; }
.signal-bars .bar:nth-child(2) { height: 11px; }
.signal-bars .bar:nth-child(3) { height: 16px; }
.signal-bars .bar:nth-child(4) { height: 20px; }

/* source status badges */
.source-card { background: #FFFFFF; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04); }
.source-name { font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.88rem; color: var(--ink); }
.source-sub { font-family: 'Inter', sans-serif; font-size: 0.74rem; color: var(--slate); margin-bottom: 6px; }
.badge { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; font-weight: 700;
    letter-spacing: 0.05em; padding: 2px 8px; border-radius: 4px; }
.badge-live { background: #CCFBF1; color: #0D9488; }
.badge-down { background: #FED7AA; color: #C2410C; }
.badge-skip { background: #E2E8F0; color: #64748B; }
.source-weight { font-family: 'JetBrains Mono', monospace; font-size: 0.76rem; color: var(--slate); margin-top: 6px; }

/* panel wrapper for charts */
.panel { background: #FFFFFF; border: 1px solid var(--border); border-radius: 12px; padding: 4px 4px 0 4px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05); margin-bottom: 1rem; }
.panel-tab { display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase; color: #FFFFFF; background: var(--ink);
    padding: 5px 12px; border-radius: 8px 8px 0 0; margin: 0 0 0 8px; }

/* commentary block */
.commentary-box { background: #FFFFFF; border: 1px solid var(--border); border-left: 4px solid var(--indigo);
    border-radius: 8px; padding: 18px 20px; font-family: 'Inter', sans-serif; font-size: 0.95rem;
    line-height: 1.6; color: #1E293B; }
.commentary-tag { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: var(--indigo);
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 8px; display: block; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.9rem;
    color: var(--slate); padding: 10px 4px; }
.stTabs [aria-selected="true"] { color: var(--indigo) !important; border-bottom-color: var(--indigo) !important; }

/* download / expander tweaks */
.streamlit-expanderHeader { font-family: 'Inter', sans-serif; font-weight: 500; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- cached fetch

@st.cache_data(show_spinner=False, ttl=1800)
def cached_fetch(keyword, window_label, geo, use_wikipedia, use_gdelt, use_reddit):
    agent = DataRetrievalAgent()
    return agent.fetch_multi_source(
        keyword, window_label=window_label, geo=geo,
        use_wikipedia=use_wikipedia, use_gdelt=use_gdelt, use_reddit=use_reddit,
    )


def signal_bars_html(score: int) -> str:
    filled = 1 if score < 35 else 2 if score < 55 else 3 if score < 75 else 4
    bars = "".join(
        f'<div class="bar{" filled" if i < filled else ""}"></div>' for i in range(4)
    )
    return f'<div class="signal-bars">{bars}</div>'


# ---------------------------------------------------------------- sidebar

st.sidebar.markdown(
    '<div class="sidebar-brand"><span class="dot"></span>TrendPulse</div>'
    '<div class="sidebar-eyebrow">Market Forecasting · Agentic AI</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sidebar-section-label">01 · Select a product</div>', unsafe_allow_html=True)
sector = st.sidebar.selectbox("Sector", taxonomy.get_sectors())
category = st.sidebar.selectbox("Category", taxonomy.get_categories(sector))
product_options = taxonomy.get_products(sector, category)
product = st.sidebar.selectbox("Product", product_options)

if product == taxonomy.CUSTOM_LABEL:
    keyword = st.sidebar.text_input("Custom keyword", value="")
else:
    keyword = product

st.sidebar.markdown('<div class="sidebar-section-label">02 · Data sources</div>', unsafe_allow_html=True)
use_wikipedia = st.sidebar.checkbox("Wikipedia pageviews", value=True)
use_gdelt = st.sidebar.checkbox("GDELT news volume", value=True)
use_reddit = st.sidebar.checkbox("Reddit conversation volume", value=True)
st.sidebar.caption("Google Trends is always included as the primary signal.")

st.sidebar.markdown('<div class="sidebar-section-label">03 · Forecast settings</div>', unsafe_allow_html=True)
window_label = st.sidebar.selectbox(
    "Historical window",
    options=["Past 12 months", "Past 5 years", "All time (since 2016)"],
    index=0,
)
geo = st.sidebar.selectbox("Region", options=["IN", "US", "GB", "Worldwide"], index=0)
geo_code = "" if geo == "Worldwide" else geo
horizon = st.sidebar.slider("Forecast horizon (weeks ahead)", min_value=4, max_value=26, value=12)

demo_mode = st.sidebar.toggle(
    "Force demo mode (synthetic data)", value=False,
    help="Use this to demo offline or if all live sources fail/rate-limit.",
)
use_ai_commentary = st.sidebar.toggle(
    "Use Claude for commentary", value=True,
    help="Requires ANTHROPIC_API_KEY in Streamlit secrets — falls back to "
         "rule-based commentary automatically if unavailable.",
)

run_btn = st.sidebar.button("Run Forecast", type="primary", use_container_width=True)

st.sidebar.markdown('<div class="sidebar-section-label">How it works</div>', unsafe_allow_html=True)
st.sidebar.caption(
    "1 · Retrieval Agent blends up to 4 independent sources into a Composite Trend Index.\n\n"
    "2 · Forecasting Agent back-tests 5 trend models and auto-selects the best.\n\n"
    "3 · The trend is extrapolated forward with a confidence band.\n\n"
    "4 · Commentary and a confidence score are generated automatically."
)

# ---------------------------------------------------------------- header

st.markdown('<div class="report-eyebrow">Market Forecasting · Agentic AI</div>', unsafe_allow_html=True)
st.markdown('<div class="report-title">Trend Extrapolation Forecast</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="report-subtitle">Select a product in the console on the left. '
    'The agent blends multiple public attention signals into a Composite Trend '
    'Index, fits the best of five trend models, and extrapolates the future trajectory.</div>',
    unsafe_allow_html=True,
)

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.fetch_info = None
    st.session_state.keyword = None

if run_btn:
    if not keyword or not keyword.strip():
        st.warning("Please choose or type a product/category keyword.")
    else:
        with st.spinner("Retrieving multi-source trend data..."):
            if demo_mode:
                ra = DataRetrievalAgent()
                synth = ra._synthetic_series(keyword, 365)
                fetch_info = {
                    "data": synth.rename(columns={"interest": "composite"}),
                    "weights": {},
                    "status": {"google_trends": "skipped", "wikipedia": "skipped",
                               "gdelt_news": "skipped", "reddit": "skipped"},
                    "is_synthetic": True,
                }
            else:
                fetch_info = cached_fetch(keyword, window_label, geo_code, use_wikipedia, use_gdelt, use_reddit)

        live_count = sum(1 for v in fetch_info["status"].values() if v == "live")
        total_possible = 1 + int(use_wikipedia) + int(use_gdelt) + int(use_reddit)
        source_coverage = (live_count / total_possible) if total_possible else 0.0
        if fetch_info["is_synthetic"]:
            source_coverage = 0.15

        with st.spinner("Fitting trend models and forecasting..."):
            forecasting_agent = ForecastingAgent()
            result = forecasting_agent.run(
                fetch_info["data"], horizon=horizon, keyword=keyword,
                value_col="composite", source_coverage=source_coverage,
            )

            if use_ai_commentary and not fetch_info["is_synthetic"]:
                api_key = st.secrets.get("ANTHROPIC_API_KEY", None)
                if api_key:
                    try:
                        ai_text = ForecastingAgent.generate_ai_commentary(
                            keyword, result.model_name, result.stats, result.model_scores,
                            fetch_info["status"], fetch_info["weights"], result.confidence_label,
                            api_key,
                        )
                        result.commentary = ai_text
                        result.commentary_source = "claude_api"
                    except Exception:
                        result.commentary_source = "rule_based_fallback"
                else:
                    result.commentary_source = "rule_based_fallback"

        st.session_state.result = result
        st.session_state.fetch_info = fetch_info
        st.session_state.keyword = keyword

result = st.session_state.result
fetch_info = st.session_state.fetch_info

if result is None:
    st.info("Set your parameters in the console and click **Run Forecast** to begin.")
else:
    kw = st.session_state.keyword

    if fetch_info["is_synthetic"]:
        st.warning(
            "⚠️ All live sources were unavailable (or demo mode was forced) — showing a "
            "**synthetic demo series** instead. The forecasting logic is identical either way.",
            icon="⚠️",
        )
    else:
        src_cols = st.columns(4)
        for i, src in enumerate(["google_trends", "wikipedia", "gdelt_news", "reddit"]):
            status = fetch_info["status"].get(src, "skipped")
            w = fetch_info["weights"].get(src)
            weight_str = f'<div class="source-weight">Blend weight: {w:.0%}</div>' if w else ""
            src_cols[i].markdown(
                f'<div class="source-card">'
                f'<div class="source-name">{SOURCE_LABELS[src]}</div>'
                f'<div class="source-sub">{SOURCE_SUBLABELS[src]}</div>'
                f'<span class="badge {STATUS_CLASS[status]}">{STATUS_TEXT[status]}</span>'
                f'{weight_str}</div>',
                unsafe_allow_html=True,
            )

    # ---- KPI row ----
    pct = result.stats["pct_change_over_horizon"]
    pct_class = "positive" if pct > 0 else ("negative" if pct < 0 else "")
    kpi_html = f"""
    <div class="kpi-row">
      <div class="kpi-card"><div class="kpi-label">Current Index</div>
        <div class="kpi-value">{result.stats['current_level']}</div></div>
      <div class="kpi-card"><div class="kpi-label">Forecast (End of Horizon)</div>
        <div class="kpi-value">{result.stats['forecast_end']}</div></div>
      <div class="kpi-card"><div class="kpi-label">Projected Change</div>
        <div class="kpi-value {pct_class}">{pct:+.1f}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Model Selected</div>
        <div class="kpi-value" style="font-size:1.05rem;">{result.model_name.replace('_',' ').title()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Confidence</div>
        <div class="kpi-value" style="font-size:1.05rem;">{result.confidence_label}</div>
        {signal_bars_html(result.confidence_score)}</div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)

    tab_forecast, tab_sources, tab_methodology = st.tabs(["Forecast", "Data Sources", "Methodology"])

    with tab_forecast:
        st.markdown('<span class="panel-tab">Composite Trend Index</span>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result.history["date"], y=result.history["interest"],
            mode="lines", name="Historical composite index", line=dict(color="#4F46E5", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=result.forecast["date"], y=result.forecast["forecast"],
            mode="lines", name="Forecast", line=dict(color="#F59E0B", width=2, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=pd.concat([result.forecast["date"], result.forecast["date"][::-1]]),
            y=pd.concat([result.forecast["ci_high"], result.forecast["ci_low"][::-1]]),
            fill="toself", fillcolor="rgba(245,158,11,0.13)",
            line=dict(color="rgba(255,255,255,0)"), name="~80% confidence band",
            showlegend=True,
        ))
        fig.update_layout(
            title=f'"{kw}" — Composite Trend Index & Forecast',
            xaxis_title="Date", yaxis_title="Composite index (0–100)",
            hovermode="x unified", height=460,
            font=dict(family="Inter, sans-serif", color="#0B1120"),
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            xaxis=dict(gridcolor="#F1F5F9"), yaxis=dict(gridcolor="#F1F5F9"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=60, l=10, r=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        tag = "✨ GENERATED BY CLAUDE" if result.commentary_source == "claude_api" else "RULE-BASED ANALYSIS"
        st.markdown(
            f'<div class="commentary-box"><span class="commentary-tag">{tag}</span>{result.commentary}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("Model back-test scores (lower RMSE = better fit)"):
            scores_df = pd.DataFrame(
                [{"model": k.replace("_", " ").title(), "rmse": round(v, 2)} for k, v in result.model_scores.items()]
            ).sort_values("rmse")
            st.dataframe(scores_df, hide_index=True, use_container_width=True)

        with st.expander("Download forecast data"):
            csv = result.forecast.to_csv(index=False).encode("utf-8")
            st.download_button("Download forecast CSV", csv, file_name=f"{kw}_forecast.csv", mime="text/csv")
            st.dataframe(result.forecast, hide_index=True, use_container_width=True)

    with tab_sources:
        if fetch_info["is_synthetic"]:
            st.info("Synthetic demo data was used — no live source breakdown available.")
        else:
            st.write(
                "Each source is independently normalized to a 0–100 scale, then blended "
                "into the Composite Trend Index using the weights shown above."
            )
            st.markdown('<span class="panel-tab">Source Breakdown</span>', unsafe_allow_html=True)
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            data = fetch_info["data"]
            fig2 = go.Figure()
            for src in ["google_trends", "wikipedia", "gdelt_news", "reddit"]:
                if src in data.columns:
                    fig2.add_trace(go.Scatter(
                        x=data["date"], y=data[src], mode="lines",
                        name=SOURCE_LABELS[src], line=dict(color=SOURCE_COLORS[src], width=1.5),
                    ))
            fig2.add_trace(go.Scatter(
                x=data["date"], y=data["composite"], mode="lines",
                name="Composite (blended)", line=dict(color="#0B1120", width=3),
            ))
            fig2.update_layout(
                title="Individual sources vs. blended Composite Trend Index",
                xaxis_title="Date", yaxis_title="Normalized index (0–100)",
                hovermode="x unified", height=420,
                font=dict(family="Inter, sans-serif", color="#0B1120"),
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#F1F5F9"), yaxis=dict(gridcolor="#F1F5F9"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(t=60, l=10, r=10, b=10),
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with tab_methodology:
        st.markdown(f"""
**Data sources**
- **Google Trends** — relative search interest (0–100 index), via `pytrends`. Primary signal, weight 50%.
- **Wikipedia** — daily pageviews on the best-matching article, via the Wikimedia REST API. Weight 20%.
- **GDELT** — global news article volume mentioning the keyword, via the GDELT DOC 2.0 API. Weight 15%.
- **Reddit** — public post-mention volume, via Reddit's keyless search endpoint. Weight 15%.

If a source is unavailable (rate-limited, no matching article, etc.), it is dropped and the
remaining weights are **automatically renormalized** to sum to 100% — the forecast never
silently breaks, it just relies on fewer signals (and the confidence score reflects that).

**Forecasting models tested**
- Linear regression — constant-rate trend
- Polynomial regression (degree 2) — accelerating/decelerating trend
- Holt's exponential smoothing — recency-weighted trend
- Holt-Winters seasonal smoothing — trend + yearly seasonality (2+ years of history required)
- ARIMA — auto order search over a small grid, selected by AIC (6+ months of history required)

The agent back-tests each candidate on a held-out tail of the historical series and
**automatically selects the model with the lowest RMSE** — no manual model choice needed.

**Confidence score**
A 0–100 score blending (a) how many of the data sources were live for this run, and
(b) how well the winning model fit the held-out back-test data. This is a simple,
transparent proxy — not a formal statistical confidence interval — intended to give a
marketing audience an honest sense of how much to trust a given forecast.

**Confidence band on the chart**
An ~80% band built from the residual standard deviation of the chosen model, widened by
√(steps ahead) to reflect growing uncertainty further into the future.
""")
