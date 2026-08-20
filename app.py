"""
Trend Extrapolation Forecasting Tool — Agentic AI Demo
--------------------------------------------------------
Market Forecasting project.

Pipeline:
  Data Retrieval Agent -> fetches historical search-interest data (Google Trends)
  Forecasting Agent     -> back-tests linear / polynomial / exponential-smoothing
                            models, auto-selects the best fit, extrapolates forward,
                            and writes plain-English forecast commentary.

Run locally:
    streamlit run app.py

Deploy on Streamlit Community Cloud:
    1. Push this folder to a public (or private) GitHub repo.
    2. Go to https://share.streamlit.io -> "New app".
    3. Point it at this repo, branch, and app.py.
    4. Deploy. requirements.txt handles dependencies automatically.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from core import DataRetrievalAgent, ForecastingAgent

st.set_page_config(page_title="Trend Extrapolation Forecasting Tool", page_icon="📈", layout="wide")

# ---------------------------------------------------------------- sidebar

st.sidebar.title("📈 Trend Forecasting Agent")
st.sidebar.caption("Market Forecasting · Agentic AI")

keyword = st.sidebar.text_input("Product / category keyword", value="electric scooter")

timeframe_label = st.sidebar.selectbox(
    "Historical window",
    options=["Past 12 months", "Past 5 years", "All time (2004–now)"],
    index=0,
)
TIMEFRAME_MAP = {
    "Past 12 months": "today 12-m",
    "Past 5 years": "today 5-y",
    "All time (2004–now)": "all",
}

geo = st.sidebar.selectbox(
    "Region",
    options=["IN", "US", "GB", "Worldwide"],
    index=0,
    format_func=lambda x: "Worldwide" if x == "Worldwide" else x,
)
geo_code = "" if geo == "Worldwide" else geo

horizon = st.sidebar.slider("Forecast horizon (periods ahead)", min_value=4, max_value=26, value=12)

demo_mode = st.sidebar.toggle(
    "Force demo mode (synthetic data)",
    value=False,
    help="Use this if Google Trends rate-limits you, or to demo offline. "
         "The app also auto-falls-back to demo data if the live fetch fails.",
)

use_ai_commentary = st.sidebar.toggle(
    "Use Claude for commentary",
    value=True,
    help="Generates the forecast commentary using the Claude API instead of the "
         "rule-based template. Requires an ANTHROPIC_API_KEY in Streamlit secrets — "
         "falls back to rule-based commentary automatically if unavailable.",
)

run_btn = st.sidebar.button("Run forecast", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works**\n\n"
    "1. Data Retrieval Agent pulls historical search interest.\n"
    "2. Forecasting Agent back-tests 3 trend models and picks the best.\n"
    "3. The trend is extrapolated forward with a confidence band.\n"
    "4. Commentary is generated automatically from the numbers."
)

# ---------------------------------------------------------------- main

st.title("Trend Extrapolation Forecasting Tool")
st.write(
    "Enter a product or category in the sidebar and run the forecast. "
    "The agent fetches historical search-interest trend data, fits simple "
    "trend models, and extrapolates the future trajectory."
)

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.source = None

if run_btn:
    if not keyword.strip():
        st.warning("Please enter a product or category keyword.")
    else:
        with st.spinner("Fetching trend data and running forecast..."):
            retrieval_agent = DataRetrievalAgent()

            if demo_mode:
                df = retrieval_agent._synthetic_series(keyword, TIMEFRAME_MAP[timeframe_label])
                source = "synthetic_demo"
            else:
                df, source = retrieval_agent.fetch(
                    keyword, timeframe=TIMEFRAME_MAP[timeframe_label], geo=geo_code
                )

            forecasting_agent = ForecastingAgent()
            result = forecasting_agent.run(df, horizon=horizon, keyword=keyword)
            # rule-based commentary is already set on `result` at this point

            if use_ai_commentary:
                api_key = st.secrets.get("ANTHROPIC_API_KEY", None)
                if api_key:
                    try:
                        ai_text = ForecastingAgent.generate_ai_commentary(
                            keyword, result.model_name, result.stats, result.model_scores, api_key
                        )
                        result.commentary = ai_text
                        result.commentary_source = "claude_api"
                    except Exception:
                        result.commentary_source = "rule_based_fallback"
                else:
                    result.commentary_source = "rule_based_fallback"

            st.session_state.result = result
            st.session_state.source = source

result = st.session_state.result

if result is None:
    st.info("Set your parameters in the sidebar and click **Run forecast** to begin.")
else:
    if st.session_state.source == "synthetic_demo":
        st.warning(
            "⚠️ Showing **synthetic demo data** — live Google Trends data wasn't used "
            "(either demo mode was forced, or the live fetch failed / was rate-limited). "
            "The forecasting logic itself is identical either way.",
            icon="⚠️",
        )
    else:
        st.success("✅ Using live Google Trends data.", icon="✅")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current interest level", result.stats["current_level"])
    col2.metric("Forecast (end of horizon)", result.stats["forecast_end"])
    col3.metric("Projected change", f"{result.stats['pct_change_over_horizon']:+.1f}%")
    col4.metric("Model selected", result.model_name.replace("_", " ").title())

    # ---- chart ----
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.history["date"], y=result.history["interest"],
        mode="lines", name="Historical interest", line=dict(color="#2563eb", width=2),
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
        title=f'Search Interest Trend & Forecast: "{keyword}"',
        xaxis_title="Date", yaxis_title="Search interest (0–100 index)",
        hovermode="x unified", height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---- commentary ----
    st.subheader("📝 Forecast Commentary")
    if result.commentary_source == "claude_api":
        st.caption("✨ Generated by Claude")
    elif result.commentary_source == "rule_based_fallback":
        st.caption("ℹ️ Using rule-based commentary — Claude API key not configured or the call failed.")
    st.write(result.commentary)

    with st.expander("Model back-test scores (lower RMSE = better fit)"):
        scores_df = pd.DataFrame(
            [{"model": k.replace("_", " ").title(), "rmse": round(v, 2)} for k, v in result.model_scores.items()]
        ).sort_values("rmse")
        st.dataframe(scores_df, hide_index=True, use_container_width=True)

    with st.expander("Download forecast data"):
        csv = result.forecast.to_csv(index=False).encode("utf-8")
        st.download_button("Download forecast CSV", csv, file_name=f"{keyword}_forecast.csv", mime="text/csv")
        st.dataframe(result.forecast, hide_index=True, use_container_width=True)
