"""
Trend Extrapolation Forecasting Tool v2 — Agentic AI Demo
--------------------------------------------------------
Market Forecasting project.

Pipeline:
  Data Retrieval Agent -> pulls a Composite Trend Index from 3 sources
                           (Google Trends, Wikipedia pageviews, GDELT news
                           volume), degrading gracefully if any source fails.
  Forecasting Agent     -> back-tests 5 trend models (linear, polynomial,
                            Holt's exponential smoothing, Holt-Winters
                            seasonal, ARIMA), auto-selects the best fit,
                            extrapolates forward, scores forecast
                            confidence, and writes commentary (via Claude,
                            with a rule-based fallback).

Run locally:
    streamlit run app.py

Deploy on Streamlit Community Cloud:
    Push to GitHub -> share.streamlit.io -> New app -> point at app.py.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from core import DataRetrievalAgent, ForecastingAgent
import taxonomy

st.set_page_config(page_title="Trend Extrapolation Forecasting Tool", page_icon="📈", layout="wide")

SOURCE_LABELS = {
    "google_trends": "Google Trends (search interest)",
    "wikipedia": "Wikipedia (article attention)",
    "gdelt_news": "GDELT (news media volume)",
}
STATUS_BADGE = {"live": "🟢 Live", "unavailable": "🟠 Unavailable — excluded", "skipped": "⚪ Skipped"}

# ---------------------------------------------------------------- cached fetch

@st.cache_data(show_spinner=False, ttl=1800)
def cached_fetch(keyword, window_label, geo, use_wikipedia, use_gdelt):
    agent = DataRetrievalAgent()
    return agent.fetch_multi_source(
        keyword, window_label=window_label, geo=geo,
        use_wikipedia=use_wikipedia, use_gdelt=use_gdelt,
    )


# ---------------------------------------------------------------- sidebar

st.sidebar.title("📈 Trend Forecasting Agent")
st.sidebar.caption("Market Forecasting · Agentic AI")

st.sidebar.markdown("**1. Choose a product**")
sector = st.sidebar.selectbox("Sector", taxonomy.get_sectors())
category = st.sidebar.selectbox("Category", taxonomy.get_categories(sector))
product_options = taxonomy.get_products(sector, category)
product = st.sidebar.selectbox("Product", product_options)

if product == taxonomy.CUSTOM_LABEL:
    keyword = st.sidebar.text_input("Type your product/category keyword", value="")
else:
    keyword = product

st.sidebar.markdown("**2. Data sources**")
use_wikipedia = st.sidebar.checkbox("Wikipedia pageviews", value=True)
use_gdelt = st.sidebar.checkbox("GDELT news volume", value=True)
st.sidebar.caption("Google Trends is always included as the primary signal.")

st.sidebar.markdown("**3. Forecast settings**")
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

run_btn = st.sidebar.button("Run forecast", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works**\n\n"
    "1. Data Retrieval Agent blends up to 3 independent sources into a "
    "Composite Trend Index.\n"
    "2. Forecasting Agent back-tests 5 trend models and picks the best.\n"
    "3. The trend is extrapolated forward with a confidence band.\n"
    "4. Commentary and a confidence score are generated automatically."
)

# ---------------------------------------------------------------- main

st.title("Trend Extrapolation Forecasting Tool")
st.write(
    "Pick a product below, or search your own. The agent blends multiple "
    "public attention signals into a Composite Trend Index, fits the best "
    "of five trend models, and extrapolates the future trajectory."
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
                    "status": {"google_trends": "skipped", "wikipedia": "skipped", "gdelt_news": "skipped"},
                    "is_synthetic": True,
                }
            else:
                fetch_info = cached_fetch(keyword, window_label, geo_code, use_wikipedia, use_gdelt)

        live_count = sum(1 for v in fetch_info["status"].values() if v == "live")
        total_possible = 1 + int(use_wikipedia) + int(use_gdelt)  # google trends always attempted
        source_coverage = (live_count / total_possible) if total_possible else 0.0
        if fetch_info["is_synthetic"]:
            source_coverage = 0.15  # synthetic data → deliberately low coverage score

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
    st.info("Set your parameters in the sidebar and click **Run forecast** to begin.")
else:
    kw = st.session_state.keyword

    # ---- data source status strip ----
    if fetch_info["is_synthetic"]:
        st.warning(
            "⚠️ All live sources were unavailable (or demo mode was forced) — "
            "showing a **synthetic demo series** instead. The forecasting logic "
            "is identical either way.",
            icon="⚠️",
        )
    else:
        cols = st.columns(3)
        for i, src in enumerate(["google_trends", "wikipedia", "gdelt_news"]):
            status = fetch_info["status"].get(src, "skipped")
            w = fetch_info["weights"].get(src)
            label = SOURCE_LABELS[src]
            badge = STATUS_BADGE[status]
            weight_str = f" · blend weight {w:.0%}" if w else ""
            cols[i].markdown(f"**{label}**\n\n{badge}{weight_str}")

    st.markdown("---")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Current index level", result.stats["current_level"])
    col2.metric("Forecast (end of horizon)", result.stats["forecast_end"])
    col3.metric("Projected change", f"{result.stats['pct_change_over_horizon']:+.1f}%")
    col4.metric("Model selected", result.model_name.replace("_", " ").title())
    col5.metric("Forecast confidence", f"{result.confidence_label} ({result.confidence_score})")

    # ---- tabs ----
    tab_forecast, tab_sources, tab_methodology = st.tabs(
        ["📊 Forecast", "🧩 Data Sources", "📖 Methodology"]
    )

    with tab_forecast:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result.history["date"], y=result.history["interest"],
            mode="lines", name="Historical composite index", line=dict(color="#2563eb", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=result.forecast["date"], y=result.forecast["forecast"],
            mode="lines", name="Forecast", line=dict(color="#f97316", width=2, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=pd.concat([result.forecast["date"], result.forecast["date"][::-1]]),
            y=pd.concat([result.forecast["ci_high"], result.forecast["ci_low"][::-1]]),
            fill="toself", fillcolor="rgba(249,115,22,0.15)",
            line=dict(color="rgba(255,255,255,0)"), name="~80% confidence band",
            showlegend=True,
        ))
        fig.update_layout(
            title=f'Composite Trend Index & Forecast: "{kw}"',
            xaxis_title="Date", yaxis_title="Composite index (0–100)",
            hovermode="x unified", height=480,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("📝 Forecast Commentary")
        if result.commentary_source == "claude_api":
            st.caption("✨ Generated by Claude")
        elif result.commentary_source == "rule_based_fallback":
            st.caption("ℹ️ Using rule-based commentary — Claude API key not configured, call failed, or synthetic data in use.")
        st.write(result.commentary)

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
                "into the Composite Trend Index shown in the Forecast tab using the weights below."
            )
            data = fetch_info["data"]
            fig2 = go.Figure()
            colors = {"google_trends": "#2563eb", "wikipedia": "#10b981", "gdelt_news": "#a855f7"}
            for src in ["google_trends", "wikipedia", "gdelt_news"]:
                if src in data.columns:
                    fig2.add_trace(go.Scatter(
                        x=data["date"], y=data[src], mode="lines",
                        name=SOURCE_LABELS[src], line=dict(color=colors[src], width=1.5),
                    ))
            fig2.add_trace(go.Scatter(
                x=data["date"], y=data["composite"], mode="lines",
                name="Composite (blended)", line=dict(color="#111827", width=3),
            ))
            fig2.update_layout(
                title="Individual sources vs. blended Composite Trend Index",
                xaxis_title="Date", yaxis_title="Normalized index (0–100)",
                hovermode="x unified", height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig2, use_container_width=True)

            st.markdown("**Source status**")
            status_df = pd.DataFrame([
                {"Source": SOURCE_LABELS[s], "Status": STATUS_BADGE[fetch_info["status"].get(s, "skipped")],
                 "Blend weight": f"{fetch_info['weights'].get(s, 0):.0%}" if fetch_info["weights"].get(s) else "—"}
                for s in ["google_trends", "wikipedia", "gdelt_news"]
            ])
            st.dataframe(status_df, hide_index=True, use_container_width=True)

    with tab_methodology:
        st.markdown(f"""
**Data sources**
- **Google Trends** — relative search interest (0–100 index), via `pytrends`. Primary signal, weight 60%.
- **Wikipedia** — daily pageviews on the best-matching article, via the Wikimedia REST API. Weight 25%.
- **GDELT** — global news article volume mentioning the keyword, via the GDELT DOC 2.0 API. Weight 15%.

If a source is unavailable (rate-limited, no matching article, etc.), it is dropped and the
remaining weights are **automatically renormalized** to sum to 100% — the forecast never
silently breaks, it just relies on fewer signals (and the confidence score reflects that).

**Forecasting models tested**
- Linear regression — constant-rate trend
- Polynomial regression (degree 2) — accelerating/decelerating trend
- Holt's exponential smoothing — recency-weighted trend
- Holt-Winters seasonal smoothing — trend + yearly seasonality (only tested with 2+ years of history)
- ARIMA — auto order search over a small grid, selected by AIC (only tested with 6+ months of history)

The agent back-tests each candidate on a held-out tail of the historical series and
**automatically selects the model with the lowest RMSE** — no manual model choice needed.

**Confidence score**
A 0–100 score blending (a) how many of the 3 data sources were live for this run, and
(b) how well the winning model fit the held-out back-test data. This is a simple,
transparent proxy — not a formal statistical confidence interval — intended to give a
marketing audience an honest sense of how much to trust a given forecast.

**Confidence band on the chart**
An ~80% band built from the residual standard deviation of the chosen model, widened by
√(steps ahead) to reflect growing uncertainty further into the future.
""")
