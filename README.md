# Trend Extrapolation Forecasting Tool (Agentic AI) — v2

**Category:** Market Forecasting
**Type:** Agentic AI — Research + Code Agent
**Output:** Interactive multi-source trend forecast with auto-generated executive commentary

## What's new in v2

- **Sector → Category → Product** browsing (curated taxonomy) instead of free-typing a
  keyword, plus a "type your own" escape hatch for anything not listed.
- **Multi-source Composite Trend Index**, not just Google Trends:
  - Google Trends (search interest) — weight 60%
  - Wikipedia pageviews (article attention) — weight 25%
  - GDELT news volume (media buzz) — weight 15%
  - If a source is unavailable, the tool **automatically drops it and renormalizes**
    the remaining weights — it never just breaks.
- **Five forecasting models** back-tested and auto-selected (up from three):
  linear regression, polynomial regression, Holt's exponential smoothing,
  Holt-Winters seasonal smoothing, and ARIMA (auto order search via AIC).
- **Forecast Confidence score (0–100)** — blends data-source coverage with model
  back-test accuracy into one number a marketing audience can read at a glance.
- **Three-tab layout** — Forecast / Data Sources / Methodology — so the tool reads
  like an actual analyst report, not just a single chart.

## What it does

You pick a product (via the dropdowns, or type your own). The agent then:

1. **Data Retrieval Agent** — independently queries all three data sources for that
   keyword, normalizes each to a 0–100 scale, and blends them into a single
   Composite Trend Index. Each source's live/unavailable status is shown transparently.
2. **Forecasting Agent** — back-tests all applicable trend models (some require
   more historical data than others — see Methodology tab in-app), picks the
   best fit by held-out RMSE, extrapolates it forward with a confidence band, and
   computes a forecast confidence score.
3. Generates an **executive-style forecast commentary** — via the Claude API by
   default (falls back to a rule-based generator if no API key is set or the call fails).

## Files

```
trend-forecaster/
├── app.py              # Streamlit UI — run this
├── core.py             # DataRetrievalAgent + ForecastingAgent
├── taxonomy.py          # Sector > Category > Product dropdown data
├── requirements.txt
├── .streamlit/config.toml
└── README.md
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a GitHub repo (`app.py`, `core.py`, `taxonomy.py`,
   `requirements.txt` at the root).
2. Go to **https://share.streamlit.io** → sign in with GitHub.
3. **New app** → select repo/branch → Main file path `app.py` → **Deploy**.
4. (Optional, for Claude commentary) Under your app's **Settings → Secrets**, add:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-your-key-here"
   ```

## Notes on data source reliability

None of the three sources require an API key, which keeps the tool fully free to run —
but none of them are official, rate-limit-free APIs either:

- **Google Trends** (`pytrends`) scrapes the Trends website and can be rate-limited,
  especially from shared cloud IPs.
- **Wikipedia** pageviews only exist for keywords that resolve to an actual Wikipedia
  article — very generic or brand-specific product names sometimes won't match.
- **GDELT** indexes global online news from 2017 onward; very niche/local products may
  return little to no coverage.

This is exactly why the tool treats data retrieval as **best-effort and additive**
rather than all-or-nothing: whichever sources succeed get blended (with renormalized
weights); if every source fails, a seeded synthetic series keeps the demo running.
The app always tells you, honestly, which sources were actually used for a given run —
this is a deliberate design choice to keep the tool trustworthy rather than making it
look more "live" than it actually was for that query.

## For your report / viva

Good things to highlight:
- The **agentic chaining**: retrieval agent's output (and its coverage) directly feeds
  into the forecasting agent's confidence scoring — the two agents aren't independent,
  they inform each other.
- The **graceful degradation** design (renormalized weights, synthetic fallback) is a
  realistic pattern used in production data pipelines, not just a toy simplification.
- The **auto model selection via back-testing** means the tool doesn't assume one
  trend shape fits every product category — it empirically picks per query.
