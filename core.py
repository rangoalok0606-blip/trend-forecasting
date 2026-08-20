"""
core.py
--------
Core logic for the Trend Extrapolation Forecasting Tool.

Two conceptual agents, as required by the project brief:

1. DataRetrievalAgent  -> fetches historical trend data (Google Trends
   search interest) for a chosen product/category. Falls back to a
   synthetic-but-realistic series if live data can't be fetched
   (rate limits / no internet), so the tool always stays demoable.

2. ForecastingAgent    -> fits several simple trend-fitting models
   (linear regression, polynomial regression, Holt's exponential
   smoothing), auto-selects the best one via a train/test split,
   extrapolates the future trajectory, and writes plain-English
   forecast commentary.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Agent 1: Data Retrieval Agent
# --------------------------------------------------------------------------

class DataRetrievalAgent:
    """Fetches historical trend (search interest) data for a keyword."""

    def __init__(self):
        self.last_source = None  # "google_trends" or "synthetic_demo"

    def fetch(self, keyword: str, timeframe: str = "today 12-m",
              geo: str = "IN") -> tuple[pd.DataFrame, str]:
        """
        Try to fetch live Google Trends data. If that fails for any
        reason (rate limit, no internet, pytrends error), fall back
        to a synthetic demo series so the app never breaks mid-demo.

        Returns (dataframe, source_label).
        dataframe has columns: ['date', 'interest']
        """
        try:
            df = self._fetch_google_trends(keyword, timeframe, geo)
            if df is not None and len(df) >= 8:
                self.last_source = "google_trends"
                return df, "google_trends"
        except Exception:
            pass

        df = self._synthetic_series(keyword, timeframe)
        self.last_source = "synthetic_demo"
        return df, "synthetic_demo"

    @staticmethod
    def _fetch_google_trends(keyword: str, timeframe: str, geo: str) -> pd.DataFrame:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=330)
        pytrends.build_payload([keyword], timeframe=timeframe, geo=geo)
        raw = pytrends.interest_over_time()

        if raw is None or raw.empty:
            raise ValueError("No data returned from Google Trends")

        raw = raw.reset_index()
        df = raw[["date", keyword]].rename(columns={keyword: "interest"})
        return df

    @staticmethod
    def _synthetic_series(keyword: str, timeframe: str) -> pd.DataFrame:
        """
        Generates a realistic-looking, deterministic (seeded by the
        keyword) search-interest series: baseline + trend + seasonality
        + noise. Used only when live data is unavailable, so the tool
        remains demoable offline / when Google rate-limits requests.
        """
        seed = int(hashlib.sha256(keyword.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)

        n_points = 52 if "12-m" in timeframe or "y" not in timeframe else 260
        dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_points, freq="W")
        n_points = len(dates)  # pandas' W-anchor can shift the actual count slightly

        baseline = 30 + rng.uniform(0, 20)
        trend_slope = rng.uniform(-0.15, 0.45)  # skewed toward growth, some decline cases
        trend = trend_slope * np.arange(n_points)

        seasonal_amp = rng.uniform(3, 10)
        seasonality = seasonal_amp * np.sin(np.linspace(0, 6 * np.pi, n_points))

        noise = rng.normal(0, 4, n_points)

        values = baseline + trend + seasonality + noise
        values = np.clip(values, 1, 100)
        # Rescale so the series peaks near 100, mimicking Google Trends' 0-100 index
        values = values / values.max() * rng.uniform(75, 100)
        values = np.clip(values, 1, 100)

        return pd.DataFrame({"date": dates, "interest": values.round(1)})


# --------------------------------------------------------------------------
# Agent 2: Forecasting Agent
# --------------------------------------------------------------------------

@dataclass
class ForecastResult:
    history: pd.DataFrame
    forecast: pd.DataFrame
    model_name: str
    model_scores: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    commentary: str = ""
    commentary_source: str = "rule_based"


class ForecastingAgent:
    """Fits candidate trend models, auto-selects the best, and extrapolates."""

    CANDIDATE_MODELS = ["linear", "polynomial", "exponential_smoothing"]

    def run(self, df: pd.DataFrame, horizon: int = 12,
            keyword: str = "this product/category") -> ForecastResult:
        df = df.copy().reset_index(drop=True)
        df["t"] = np.arange(len(df))

        scores = self._evaluate_models(df)
        best_model = min(scores, key=scores.get)

        forecast_df, ci_low, ci_high = self._fit_and_extrapolate(df, best_model, horizon)

        stats = self._compute_stats(df, forecast_df)
        commentary = self._generate_commentary(keyword, best_model, stats, scores)

        return ForecastResult(
            history=df[["date", "interest"]],
            forecast=forecast_df,
            model_name=best_model,
            model_scores=scores,
            stats=stats,
            commentary=commentary,
        )

    # ---- model evaluation (train/test split on history) ----

    def _evaluate_models(self, df: pd.DataFrame) -> dict:
        n = len(df)
        split = max(int(n * 0.85), n - 8)
        train, test = df.iloc[:split], df.iloc[split:]

        scores = {}
        for model in self.CANDIDATE_MODELS:
            try:
                preds = self._fit_predict_for_eval(train, test, model)
                scores[model] = float(np.sqrt(mean_squared_error(test["interest"], preds)))
            except Exception:
                scores[model] = np.inf
        return scores

    def _fit_predict_for_eval(self, train: pd.DataFrame, test: pd.DataFrame, model: str) -> np.ndarray:
        if model == "linear":
            reg = LinearRegression().fit(train[["t"]], train["interest"])
            return reg.predict(test[["t"]])

        if model == "polynomial":
            poly = PolynomialFeatures(degree=2)
            Xtr = poly.fit_transform(train[["t"]])
            Xte = poly.transform(test[["t"]])
            reg = LinearRegression().fit(Xtr, train["interest"])
            return reg.predict(Xte)

        if model == "exponential_smoothing":
            from statsmodels.tsa.holtwinters import Holt
            fit = Holt(train["interest"].values, initialization_method="estimated").fit()
            return fit.forecast(len(test))

        raise ValueError(model)

    # ---- final fit + extrapolation ----

    def _fit_and_extrapolate(self, df: pd.DataFrame, model: str, horizon: int):
        n = len(df)
        future_t = np.arange(n, n + horizon)
        last_date = df["date"].iloc[-1]
        freq = pd.infer_freq(df["date"]) or "W"
        future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]

        if model == "linear":
            reg = LinearRegression().fit(df[["t"]], df["interest"])
            preds = reg.predict(future_t.reshape(-1, 1))
            resid_std = np.std(df["interest"] - reg.predict(df[["t"]]))

        elif model == "polynomial":
            poly = PolynomialFeatures(degree=2)
            X = poly.fit_transform(df[["t"]])
            reg = LinearRegression().fit(X, df["interest"])
            preds = reg.predict(poly.transform(future_t.reshape(-1, 1)))
            resid_std = np.std(df["interest"] - reg.predict(X))

        else:  # exponential_smoothing
            from statsmodels.tsa.holtwinters import Holt
            fit = Holt(df["interest"].values, initialization_method="estimated").fit()
            preds = fit.forecast(horizon)
            resid_std = np.std(fit.fittedvalues - df["interest"].values)

        preds = np.clip(preds, 0, None)
        # widening confidence band the further out we forecast
        widen = np.sqrt(np.arange(1, horizon + 1))
        ci_low = np.clip(preds - 1.28 * resid_std * widen, 0, None)   # ~80% band
        ci_high = preds + 1.28 * resid_std * widen

        forecast_df = pd.DataFrame({
            "date": future_dates,
            "forecast": preds.round(1),
            "ci_low": ci_low.round(1),
            "ci_high": ci_high.round(1),
        })
        return forecast_df, ci_low, ci_high

    # ---- stats + commentary ----

    @staticmethod
    def _compute_stats(df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
        start_val = df["interest"].iloc[-min(8, len(df)):].mean()
        end_val = forecast_df["forecast"].iloc[-1]
        pct_change = ((end_val - start_val) / max(start_val, 1e-6)) * 100

        recent_window = min(8, len(df) - 1)
        recent_slope = (df["interest"].iloc[-1] - df["interest"].iloc[-recent_window - 1]) / recent_window
        overall_slope = (df["interest"].iloc[-1] - df["interest"].iloc[0]) / max(len(df) - 1, 1)

        return {
            "current_level": round(df["interest"].iloc[-1], 1),
            "recent_avg": round(start_val, 1),
            "forecast_end": round(end_val, 1),
            "pct_change_over_horizon": round(pct_change, 1),
            "recent_slope_per_period": round(recent_slope, 2),
            "overall_slope_per_period": round(overall_slope, 2),
            "horizon_periods": len(forecast_df),
        }

    @staticmethod
    def _generate_commentary(keyword: str, model: str, stats: dict, scores: dict) -> str:
        pct = stats["pct_change_over_horizon"]
        horizon = stats["horizon_periods"]

        if pct > 15:
            direction = "a strong upward trajectory"
            implication = (
                "This signals rising demand or attention — a good window for increasing "
                "marketing spend, expanding inventory, or launching related campaigns."
            )
        elif pct > 4:
            direction = "a moderate, steady upward trend"
            implication = (
                "Interest is growing gradually rather than spiking, suggesting sustainable "
                "rather than hype-driven demand."
            )
        elif pct > -4:
            direction = "a roughly flat / stable trend"
            implication = (
                "Demand appears to have plateaued. This is a reasonable time to differentiate "
                "through messaging or pricing rather than rely on organic momentum."
            )
        elif pct > -15:
            direction = "a mild downward trend"
            implication = (
                "Interest is softening. Worth monitoring closely and considering diversification "
                "or refreshed positioning before the decline accelerates."
            )
        else:
            direction = "a sharp downward trend"
            implication = (
                "This is a meaningful decline in attention. Re-evaluate marketing investment in "
                "this category and investigate whether it's seasonal or structural."
            )

        model_label = {
            "linear": "a linear trend line",
            "polynomial": "a curved (polynomial) trend model",
            "exponential_smoothing": "Holt's exponential smoothing model (trend-aware)",
        }[model]

        momentum_note = ""
        if stats["recent_slope_per_period"] * stats["overall_slope_per_period"] < 0:
            momentum_note = (
                " Note: the recent short-term slope points in the opposite direction of the "
                "long-term trend, suggesting a possible turning point worth watching."
            )

        text = (
            f"Based on historical search-interest data for \"{keyword}\", the agent selected "
            f"{model_label} (best fit among the candidates tested via back-testing, "
            f"RMSE={scores.get(model, float('nan')):.2f}). "
            f"The forecast projects {direction} over the next {horizon} periods, with an "
            f"estimated {pct:+.1f}% change from the recent average level "
            f"({stats['recent_avg']}) to the projected level at the end of the horizon "
            f"({stats['forecast_end']}).{momentum_note} {implication}"
        )
        return text

    @staticmethod
    def generate_ai_commentary(keyword: str, model: str, stats: dict, scores: dict,
                                api_key: str) -> str:
        """
        Uses the Claude API to generate richer, more analytical forecast
        commentary from the computed numbers (rather than the rule-based
        template in `_generate_commentary`). Requires an Anthropic API key.
        Raises on any failure — caller should catch and fall back to the
        rule-based commentary.
        """
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

        model_label = {
            "linear": "a linear trend line",
            "polynomial": "a curved (polynomial, degree-2) trend model",
            "exponential_smoothing": "Holt's exponential smoothing model (trend-aware)",
        }[model]

        prompt = f"""You are a market forecasting analyst writing a short commentary for a
marketing team. Here is the output of a trend-extrapolation model run on Google search
interest data for the product/category "{keyword}":

- Model selected: {model_label} (chosen automatically via back-testing; RMSE={scores.get(model, float('nan')):.2f})
- Current search-interest level (0-100 index): {stats['current_level']}
- Recent average level (last ~8 periods): {stats['recent_avg']}
- Forecast level at end of horizon: {stats['forecast_end']}
- Projected % change over the {stats['horizon_periods']}-period horizon: {stats['pct_change_over_horizon']:+.1f}%
- Recent short-term slope (per period): {stats['recent_slope_per_period']}
- Overall long-term slope (per period): {stats['overall_slope_per_period']}

Write a concise (100-140 word) forecast commentary in plain English for a marketing
audience. Cover: (1) the direction and strength of the trend, (2) what it likely means
for demand/attention, (3) one concrete, actionable marketing implication, and (4) a brief
caveat about forecast uncertainty. Do not use bullet points — write flowing prose. Do not
repeat the raw numbers verbatim; interpret them."""

        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )

        text_blocks = [block.text for block in response.content if block.type == "text"]
        result = " ".join(text_blocks).strip()
        if not result:
            raise ValueError("Empty response from Claude API")
        return result
