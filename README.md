# Trend Extrapolation Forecasting Tool (Agentic AI)

**Category:** Market Forecasting
**Type:** Agentic AI — Research + Code Agent
**Output:** Interactive trend extrapolation chart with auto-generated forecast commentary

## What it does

You give the tool a product or category (e.g. *"electric scooter"*, *"protein powder"*,
*"cryptocurrency"*). It then:

1. **Data Retrieval Agent** — fetches historical Google search-interest data for that
   keyword (via `pytrends`, the unofficial Google Trends API wrapper).
2. **Forecasting Agent** — back-tests three simple trend-fitting techniques
   (linear regression, polynomial regression, Holt's exponential smoothing) on the
   historical data, automatically picks whichever fits best (lowest RMSE on a held-out
   tail of the series), and extrapolates it forward for a chosen horizon with a
   confidence band.
3. Generates a **plain-English forecast commentary** — direction of the trend,
   % change over the horizon, and a marketing-relevant takeaway — entirely
   programmatically from the computed statistics.

This is the "agentic" part: two distinct agent roles (retrieval + forecasting) chained
together, each making its own decision (fallback data source; best-fit model) without
you manually choosing them.

## Files

```
trend-forecaster/
├── app.py              # Streamlit UI — run this
├── core.py             # DataRetrievalAgent + ForecastingAgent (the actual logic)
├── requirements.txt    # dependencies
├── .streamlit/config.toml
└── sample_chart.png    # example output for your report
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Deploy on Streamlit Community Cloud (free)

1. Create a new GitHub repo and push this whole `trend-forecaster/` folder to it
   (make sure `app.py`, `core.py`, and `requirements.txt` are at the repo root, or
   note the subfolder path).
2. Go to **https://share.streamlit.io** and sign in with GitHub.
3. Click **"New app"** → select your repo/branch → set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically and
   gives you a public link (e.g. `https://your-app-name.streamlit.app`) — use that
   link in your submission.

### Setting up Claude-generated commentary

The app uses the Claude API to write the forecast commentary (toggleable in the
sidebar; falls back to rule-based commentary automatically if no key is set).

**Locally:**
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml and paste your real ANTHROPIC_API_KEY
```

**On Streamlit Cloud:**
1. Open your deployed app → **Settings → Secrets**.
2. Add:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-your-key-here"
   ```
3. Save — the app redeploys automatically and picks it up via `st.secrets`.

Get an API key at **https://console.anthropic.com** (requires setting up billing;
a few cents covers many demo runs since each commentary call is short).

## Important note on Google Trends reliability

`pytrends` scrapes Google Trends and is **not an official API** — Google frequently
rate-limits or temporarily blocks repeated requests (HTTP 429), especially from cloud
IPs like Streamlit Cloud's. To keep the tool always demoable:

- The app **automatically falls back** to a realistic **synthetic demo series**
  (seeded by the keyword, so results are consistent per keyword) if the live fetch
  fails.
- A **"Force demo mode"** toggle in the sidebar lets you show this deliberately —
  useful for a live class demo where you don't want to risk a rate-limit mid-presentation.
- The app clearly labels which data source was used (live vs. synthetic) so this is
  never misrepresented.

If you want livelier demo reliability, you can also swap the data source for actual
sales/shipment data (e.g. a CSV you already have) — `core.py`'s `DataRetrievalAgent`
is written so you can add a `fetch_from_csv()` method alongside `fetch()` with minimal
changes; the `ForecastingAgent` doesn't care where the `date`/`interest` columns came from.

## Methodology (for your report write-up)

- **Historical data**: Google Trends relative search interest (0–100 index), weekly
  granularity, configurable window (12 months / 5 years / all-time) and region.
- **Model candidates**:
  - *Linear regression* — captures a constant-rate trend.
  - *Polynomial regression (degree 2)* — captures accelerating/decelerating trends.
  - *Holt's exponential smoothing* — a classical trend-aware forecasting method that
    weights recent observations more heavily.
- **Model selection**: an 85/15 train/test split on the historical series; the agent
  computes RMSE for each candidate on the held-out portion and selects the lowest.
  This is a simple, transparent proxy for "which trend shape best matches this
  category's recent behavior."
- **Confidence band**: an ~80% band built from the residual standard deviation of the
  chosen model, widened by √(steps ahead) to reflect growing uncertainty further into
  the future — a standard, simple approach appropriate for this level of forecasting
  (not a full statistical prediction interval, but directionally honest).
- **Commentary generation**: by default, an actual **Claude API call** (model:
  `claude-sonnet-5`) is given the computed stats — trend direction, % change,
  short-term vs. long-term slope, model chosen — and writes a concise, marketing-
  oriented commentary in plain English. If no API key is configured (or the call
  fails for any reason, e.g. no internet), the agent falls back to a deterministic
  rule-based commentary generator so the tool always produces a result.

## Possible extensions (if you want to go further)

- Add a second data source (e.g. sales CSV upload) and let the agent blend/compare
  both signals.
- Swap the rule-based commentary for an actual Claude API call that reasons over the
  computed stats and writes richer commentary (would need an API key — ask if you
  want this wired in).
- Add seasonality decomposition (e.g. `statsmodels` STL) for categories with strong
  seasonal patterns (e.g. "diwali gifts", "winter jackets").
