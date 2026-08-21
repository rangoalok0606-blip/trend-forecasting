"""
core.py
--------
Core logic for the Trend Extrapolation Forecasting Tool (v2).

Two agent roles, chained together:

1. DataRetrievalAgent
   Pulls historical "attention" data for a product/category from THREE
   independent, free, keyless public sources and blends them into a
   single Composite Trend Index:
     - Google Trends (search interest) via pytrends        [weight 0.60]
     - Wikipedia pageviews (article attention) via REST API [weight 0.25]
     - GDELT news volume (media buzz) via GDELT DOC 2.0 API [weight 0.15]
   If a source is unavailable (rate-limited, no matching article, etc.)
   it is dropped and the remaining weights are renormalized — the tool
   degrades gracefully instead of failing outright. If ALL sources fail,
   it falls back to a seeded synthetic series so the app stays demoable.

2. ForecastingAgent
   Back-tests five candidate trend-fitting techniques (linear regression,
   polynomial regression, Holt's exponential smoothing, Holt-Winters
   seasonal smoothing, and ARIMA with a small order search), auto-selects
   the best fit via held-out RMSE, extrapolates forward with a confidence
   band, computes a forecast confidence score, and writes commentary
   (via the Claude API, with a rule-based fallback).
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")

USER_AGENT = "TrendForecastingTool/2.0 (educational project; contact: demo@example.com)"

WINDOW_DAYS = {
    "Past 12 months": 365,
    "Past 5 years": 365 * 5,
    "All time (since 2016)": 365 * 9,  # capped — Wikipedia pageviews API starts mid-2015
}


def _trends_timeframe(window_label: str) -> str:
    if window_label == "Past 12 months":
        return "today 12-m"
    if window_label == "Past 5 years":
        return "today 5-y"
    return "2016-01-01 " + datetime.today().strftime("%Y-%m-%d")


DEFAULT_WEIGHTS = {"google_trends": 0.50, "wikipedia": 0.20, "gdelt_news": 0.15, "reddit": 0.15}


# --------------------------------------------------------------------------
# Agent 1: Data Retrieval Agent
# --------------------------------------------------------------------------

class DataRetrievalAgent:
    """Fetches and blends multi-source historical attention data for a keyword."""

    def fetch_multi_source(self, keyword: str, window_label: str = "Past 12 months",
                            geo: str = "IN", use_wikipedia: bool = True,
                            use_gdelt: bool = True, use_reddit: bool = True) -> dict:
        """
        Returns a dict with:
          - 'data': weekly-resampled DataFrame with columns
                     [date, google_trends?, wikipedia?, gdelt_news?, reddit?, composite]
                     (only the successfully-fetched source columns are present)
          - 'weights': dict of the renormalized weights actually used
          - 'status': dict[source_name -> 'live' | 'unavailable' | 'skipped']
          - 'is_synthetic': bool — True if every real source failed
        """
        window_days = WINDOW_DAYS.get(window_label, 365)
        end_date = datetime.today()
        start_date = end_date - timedelta(days=window_days)

        status = {}
        series = {}

        # --- Google Trends ---
        try:
            gt = self._fetch_google_trends(keyword, _trends_timeframe(window_label), geo)
            series["google_trends"] = gt
            status["google_trends"] = "live"
        except Exception:
            status["google_trends"] = "unavailable"

        # --- Wikipedia ---
        if use_wikipedia:
            try:
                wp = self._fetch_wikipedia_pageviews(keyword, start_date, end_date)
                series["wikipedia"] = wp
                status["wikipedia"] = "live"
            except Exception:
                status["wikipedia"] = "unavailable"
        else:
            status["wikipedia"] = "skipped"

        # --- GDELT news volume ---
        if use_gdelt:
            try:
                gd = self._fetch_gdelt_volume(keyword, start_date, end_date)
                series["gdelt_news"] = gd
                status["gdelt_news"] = "live"
            except Exception:
                status["gdelt_news"] = "unavailable"
        else:
            status["gdelt_news"] = "skipped"

        # --- Reddit conversation volume ---
        if use_reddit:
            try:
                rd = self._fetch_reddit_mentions(keyword, start_date, end_date)
                series["reddit"] = rd
                status["reddit"] = "live"
            except Exception:
                status["reddit"] = "unavailable"
        else:
            status["reddit"] = "skipped"

        if not series:
            synth = self._synthetic_series(keyword, window_days)
            return {
                "data": synth.rename(columns={"interest": "composite"}),
                "weights": {},
                "status": status,
                "is_synthetic": True,
            }

        combined, weights = self._build_composite(series)
        return {"data": combined, "weights": weights, "status": status, "is_synthetic": False}

    # ---- individual source fetchers ----

    @staticmethod
    def _fetch_google_trends(keyword: str, timeframe: str, geo: str) -> pd.Series:
        from pytrends.request import TrendReq

        pytrends = TrendReq(hl="en-US", tz=330)
        pytrends.build_payload([keyword], timeframe=timeframe, geo=geo)
        raw = pytrends.interest_over_time()
        if raw is None or raw.empty:
            raise ValueError("No data returned from Google Trends")
        raw = raw.reset_index()
        s = raw.set_index("date")[keyword].astype(float)
        s.name = "google_trends"
        return s

    @staticmethod
    def _resolve_wikipedia_title(keyword: str) -> str:
        url = "https://en.wikipedia.org/w/api.php"
        params = {"action": "query", "list": "search", "srsearch": keyword,
                   "format": "json", "srlimit": 1}
        r = requests.get(url, params=params, timeout=8, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        hits = r.json().get("query", {}).get("search", [])
        if not hits:
            raise ValueError(f"No Wikipedia article found for '{keyword}'")
        return hits[0]["title"].replace(" ", "_")

    def _fetch_wikipedia_pageviews(self, keyword: str, start_date: datetime, end_date: datetime) -> pd.Series:
        title = self._resolve_wikipedia_title(keyword)
        s_str = start_date.strftime("%Y%m%d") + "00"
        e_str = end_date.strftime("%Y%m%d") + "00"
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
               f"en.wikipedia/all-access/user/{title}/daily/{s_str}/{e_str}")
        r = requests.get(url, timeout=10, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        items = r.json().get("items", [])
        if not items:
            raise ValueError("No Wikipedia pageview data in range")
        df = pd.DataFrame(items)
        df["date"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H")
        s = df.set_index("date")["views"].astype(float)
        s.name = "wikipedia"
        return s

    @staticmethod
    def _fetch_gdelt_volume(keyword: str, start_date: datetime, end_date: datetime) -> pd.Series:
        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {
            "query": keyword,
            "mode": "timelinevolinfo",
            "format": "json",
            "startdatetime": start_date.strftime("%Y%m%d") + "000000",
            "enddatetime": end_date.strftime("%Y%m%d") + "235959",
        }
        r = requests.get(url, params=params, timeout=15, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        data = r.json()
        timeline = data.get("timeline", [])
        if not timeline:
            raise ValueError("No GDELT timeline data")
        points = timeline[0].get("data", [])
        if not points:
            raise ValueError("Empty GDELT series")
        df = pd.DataFrame(points)
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d%H%M%S", errors="coerce")
        df = df.dropna(subset=["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
        if df.empty:
            raise ValueError("Unparseable GDELT series")
        s = df.set_index("date")["value"].astype(float)
        s.name = "gdelt_news"
        return s

    @staticmethod
    def _fetch_reddit_mentions(keyword: str, start_date: datetime, end_date: datetime) -> pd.Series:
        """
        Weekly Reddit post-mention volume for the keyword, via Reddit's public
        (keyless) search JSON endpoint. This is a lightweight proxy for social
        conversation volume. Reddit enforces rate limits and expects a
        descriptive User-Agent; we fetch up to 100 recent matching posts and
        bucket them by week using their creation timestamp.
        """
        url = "https://www.reddit.com/search.json"
        params = {"q": keyword, "sort": "new", "limit": 100, "t": "year"}
        r = requests.get(url, params=params, timeout=10, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        posts = r.json().get("data", {}).get("children", [])
        if not posts:
            raise ValueError("No Reddit posts found")

        timestamps = [p["data"]["created_utc"] for p in posts if "data" in p and "created_utc" in p["data"]]
        if not timestamps:
            raise ValueError("No usable Reddit timestamps")

        df = pd.DataFrame({"date": pd.to_datetime(timestamps, unit="s")})
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        if df.empty:
            raise ValueError("No Reddit posts within the selected window")

        weekly_counts = df.set_index("date").resample("W").size()
        weekly_counts.name = "reddit"
        return weekly_counts

    @staticmethod
    def _build_composite(series: dict) -> tuple[pd.DataFrame, dict]:
        combined = pd.DataFrame(series)
        combined = combined.resample("W").mean()
        combined = combined.interpolate(limit_direction="both")
        combined = combined.dropna(how="all")

        norm = combined.copy()
        for col in norm.columns:
            cmin, cmax = norm[col].min(), norm[col].max()
            norm[col] = ((norm[col] - cmin) / (cmax - cmin) * 100) if cmax > cmin else 50.0

        active_weights = {k: v for k, v in DEFAULT_WEIGHTS.items() if k in norm.columns}
        total = sum(active_weights.values()) or 1.0
        active_weights = {k: v / total for k, v in active_weights.items()}

        norm["composite"] = sum(norm[k] * w for k, w in active_weights.items())
        norm = norm.round(1).reset_index().rename(columns={"index": "date"})
        return norm, active_weights

    @staticmethod
    def _synthetic_series(keyword: str, window_days: int) -> pd.DataFrame:
        """Seeded synthetic fallback used only if every live source fails."""
        seed = int(hashlib.sha256(keyword.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)

        n_points = max(int(window_days / 7), 20)
        dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_points, freq="W")
        n_points = len(dates)

        baseline = 30 + rng.uniform(0, 20)
        trend_slope = rng.uniform(-0.15, 0.45)
        trend = trend_slope * np.arange(n_points)
        seasonal_amp = rng.uniform(3, 10)
        seasonality = seasonal_amp * np.sin(np.linspace(0, 6 * np.pi, n_points))
        noise = rng.normal(0, 4, n_points)

        values = baseline + trend + seasonality + noise
        values = np.clip(values, 1, 100)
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
    confidence_score: int = 0
    confidence_label: str = "Medium"


class ForecastingAgent:
    """Fits candidate trend models, auto-selects the best, and extrapolates."""

    BASE_MODELS = ["linear", "polynomial", "exponential_smoothing"]

    def run(self, df: pd.DataFrame, horizon: int = 12,
            keyword: str = "this product/category",
            value_col: str = "composite",
            source_coverage: float = 1.0) -> ForecastResult:
        df = df[["date", value_col]].rename(columns={value_col: "interest"}).copy()
        df = df.dropna().reset_index(drop=True)
        df["t"] = np.arange(len(df))

        candidates = list(self.BASE_MODELS)
        if len(df) >= 26:
            candidates.append("arima")
        if len(df) >= 104:
            candidates.append("holt_winters")

        scores = self._evaluate_models(df, candidates)
        best_model = min(scores, key=scores.get)

        forecast_df = self._fit_and_extrapolate(df, best_model, horizon)
        stats = self._compute_stats(df, forecast_df)
        commentary = self._generate_commentary(keyword, best_model, stats, scores)

        conf_score, conf_label = self._confidence(scores[best_model], df, source_coverage)

        return ForecastResult(
            history=df[["date", "interest"]],
            forecast=forecast_df,
            model_name=best_model,
            model_scores=scores,
            stats=stats,
            commentary=commentary,
            confidence_score=conf_score,
            confidence_label=conf_label,
        )

    # ---- model evaluation (train/test split on history) ----

    def _evaluate_models(self, df: pd.DataFrame, candidates: list) -> dict:
        n = len(df)
        split = max(int(n * 0.85), n - 8)
        train, test = df.iloc[:split], df.iloc[split:]

        scores = {}
        for model in candidates:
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

        if model == "holt_winters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            fit = ExponentialSmoothing(
                train["interest"].values, trend="add", seasonal="add",
                seasonal_periods=52, initialization_method="estimated",
            ).fit()
            return fit.forecast(len(test))

        if model == "arima":
            return self._arima_forecast(train["interest"].values, len(test))

        raise ValueError(model)

    @staticmethod
    def _arima_forecast(train_values: np.ndarray, steps: int) -> np.ndarray:
        """Small grid search over ARIMA orders, picking lowest AIC."""
        from statsmodels.tsa.arima.model import ARIMA

        best_aic, best_fit = np.inf, None
        for order in [(1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (2, 1, 2)]:
            try:
                fit = ARIMA(train_values, order=order).fit()
                if fit.aic < best_aic:
                    best_aic, best_fit = fit.aic, fit
            except Exception:
                continue
        if best_fit is None:
            raise ValueError("No ARIMA order converged")
        return np.asarray(best_fit.forecast(steps))

    # ---- final fit + extrapolation ----

    def _fit_and_extrapolate(self, df: pd.DataFrame, model: str, horizon: int) -> pd.DataFrame:
        n = len(df)
        future_t = np.arange(n, n + horizon)
        last_date = df["date"].iloc[-1]
        future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq="W")[1:]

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

        elif model == "exponential_smoothing":
            from statsmodels.tsa.holtwinters import Holt
            fit = Holt(df["interest"].values, initialization_method="estimated").fit()
            preds = fit.forecast(horizon)
            resid_std = np.std(fit.fittedvalues - df["interest"].values)

        elif model == "holt_winters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            fit = ExponentialSmoothing(
                df["interest"].values, trend="add", seasonal="add",
                seasonal_periods=52, initialization_method="estimated",
            ).fit()
            preds = fit.forecast(horizon)
            resid_std = np.std(fit.fittedvalues - df["interest"].values)

        else:  # arima
            from statsmodels.tsa.arima.model import ARIMA
            best_aic, best_fit = np.inf, None
            for order in [(1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (2, 1, 2)]:
                try:
                    fit = ARIMA(df["interest"].values, order=order).fit()
                    if fit.aic < best_aic:
                        best_aic, best_fit = fit.aic, fit
                except Exception:
                    continue
            preds = np.asarray(best_fit.forecast(horizon))
            resid_std = np.std(best_fit.resid)

        preds = np.clip(preds, 0, None)
        widen = np.sqrt(np.arange(1, horizon + 1))
        ci_low = np.clip(preds - 1.28 * resid_std * widen, 0, None)
        ci_high = preds + 1.28 * resid_std * widen

        return pd.DataFrame({
            "date": future_dates,
            "forecast": preds.round(1),
            "ci_low": ci_low.round(1),
            "ci_high": ci_high.round(1),
        })

    # ---- stats, confidence, commentary ----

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
    def _confidence(best_rmse: float, df: pd.DataFrame, source_coverage: float) -> tuple[int, str]:
        """
        Blends (a) how many independent data sources agreed / were live,
        and (b) how well the winning model back-tested, into a single
        0-100 confidence score for a non-technical marketing audience.
        """
        data_range = max(df["interest"].max() - df["interest"].min(), 1.0)
        norm_rmse = min(best_rmse / data_range, 1.0)  # 0 = perfect fit, 1 = poor
        fit_score = (1 - norm_rmse) * 100

        score = round(0.5 * (source_coverage * 100) + 0.5 * fit_score)
        score = int(np.clip(score, 5, 97))

        if score >= 75:
            label = "High"
        elif score >= 50:
            label = "Medium"
        else:
            label = "Low"
        return score, label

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
            "holt_winters": "a Holt-Winters seasonal smoothing model (trend + seasonality-aware)",
            "arima": "an ARIMA model (auto-selected order via AIC)",
        }[model]

        momentum_note = ""
        if stats["recent_slope_per_period"] * stats["overall_slope_per_period"] < 0:
            momentum_note = (
                " Note: the recent short-term slope points in the opposite direction of the "
                "long-term trend, suggesting a possible turning point worth watching."
            )

        text = (
            f"Based on blended multi-source attention data for \"{keyword}\", the agent selected "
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
                                source_status: dict, weights: dict, confidence_label: str,
                                api_key: str) -> str:
        """Richer commentary written by the Claude API. Raises on failure — caller falls back."""
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

        model_label = {
            "linear": "a linear trend line",
            "polynomial": "a curved (polynomial, degree-2) trend model",
            "exponential_smoothing": "Holt's exponential smoothing model (trend-aware)",
            "holt_winters": "a Holt-Winters seasonal smoothing model",
            "arima": "an ARIMA model (order auto-selected via AIC)",
        }[model]

        sources_desc = ", ".join(
            f"{k.replace('_', ' ').title()} ({'live' if v == 'live' else v})"
            for k, v in source_status.items()
        )
        weights_desc = ", ".join(f"{k.replace('_', ' ').title()}: {v:.0%}" for k, v in weights.items()) or "N/A (synthetic data)"

        prompt = f"""You are a senior market forecasting analyst at a data consultancy, writing a
short executive commentary for a marketing team's forecast report on "{keyword}".

Data sources used (a Composite Trend Index blending multiple signals): {sources_desc}
Blend weights: {weights_desc}
Forecast confidence: {confidence_label}

Model output:
- Model selected: {model_label} (chosen via back-testing; RMSE={scores.get(model, float('nan')):.2f})
- Current index level (0-100): {stats['current_level']}
- Recent average level (last ~8 periods): {stats['recent_avg']}
- Forecast level at end of horizon: {stats['forecast_end']}
- Projected % change over the {stats['horizon_periods']}-period horizon: {stats['pct_change_over_horizon']:+.1f}%
- Recent short-term slope (per period): {stats['recent_slope_per_period']}
- Overall long-term slope (per period): {stats['overall_slope_per_period']}

Write a concise (120-160 word) executive commentary in plain English. Cover: (1) the
direction and strength of the trend and what's driving confidence in it (mention the
multi-source blend briefly), (2) what it likely means for demand/attention, (3) one
concrete, actionable marketing implication, and (4) a brief caveat about forecast
uncertainty appropriate to the stated confidence level. Write flowing prose, no bullet
points. Do not just restate the raw numbers — interpret them like an analyst would."""

        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=450,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [block.text for block in response.content if block.type == "text"]
        result = " ".join(text_blocks).strip()
        if not result:
            raise ValueError("Empty response from Claude API")
        return result
