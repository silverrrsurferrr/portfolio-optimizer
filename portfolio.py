"""Portfolio construction, frontier, risk and walk-forward backtest logic (UI-free so it can be tested)."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pypfopt import (
    BlackLittermanModel,
    EfficientFrontier,
    HRPOpt,
    black_litterman,
    expected_returns,
    objective_functions,
    risk_models,
)

import scipy.cluster.hierarchy as _sch

warnings.filterwarnings("ignore", category=UserWarning)

# Compatibility: PyPortfolioOpt's HRP reads a private SciPy constant that newer SciPy releases removed.
if not hasattr(_sch, "_LINKAGE_METHODS"):
    _sch._LINKAGE_METHODS = {"single": 0, "complete": 1, "average": 2, "centroid": 3,
                             "median": 4, "ward": 5, "weighted": 6}

DATA = Path(__file__).resolve().parent / "data"
TRADING_DAYS = 252

OBJECTIVES = {
    "Max Sharpe ratio": "max_sharpe",
    "Minimum volatility": "min_vol",
    "Target return": "target_return",
    "Target volatility": "target_vol",
    "Hierarchical risk parity": "hrp",
    "Black-Litterman (your views)": "black_litterman",
    "Equal weight (1/N)": "equal",
}
RETURN_MODELS = {
    "Historical mean": "mean",
    "Exponentially weighted mean": "ema",
    "CAPM (beta to S&P 500)": "capm",
}
RISK_MODELS = {
    "Ledoit-Wolf shrinkage": "ledoit_wolf",
    "Sample covariance": "sample",
    "Exponentially weighted": "exp",
}


@dataclass
class Settings:
    objective: str = "max_sharpe"
    return_model: str = "mean"
    risk_model: str = "ledoit_wolf"
    max_weight: float = 0.35
    min_weight: float = 0.0
    risk_free: float = 0.04
    l2_gamma: float = 0.0
    target: float | None = None
    views: dict = field(default_factory=dict)        # ticker -> expected annual return
    confidences: dict = field(default_factory=dict)  # ticker -> 0..1


def load():
    prices = pd.read_csv(DATA / "prices.csv", index_col="date", parse_dates=True)
    assets = pd.read_csv(DATA / "assets.csv")
    meta = json.loads((DATA / "meta.json").read_text())
    tbill = pd.read_csv(DATA / "tbill.csv", index_col="date", parse_dates=True)["yield"]
    return prices, assets, meta, tbill


def window(prices: pd.DataFrame, tickers: list[str], end=None, days: int = 3 * TRADING_DAYS) -> pd.DataFrame:
    """Trailing price window, keeping only assets with complete history inside it."""
    p = prices.loc[:end, tickers].iloc[-days:]
    return p.dropna(axis=1)


def estimate(p: pd.DataFrame, s: Settings, market: pd.Series | None = None):
    if s.return_model == "ema":
        mu = expected_returns.ema_historical_return(p, span=TRADING_DAYS)
    elif s.return_model == "capm":
        mkt = market.reindex(p.index).to_frame("SPY") if market is not None else None
        mu = expected_returns.capm_return(p, market_prices=mkt, risk_free_rate=s.risk_free)
    else:
        mu = expected_returns.mean_historical_return(p)
    if s.risk_model == "sample":
        cov = risk_models.sample_cov(p)
    elif s.risk_model == "exp":
        cov = risk_models.exp_cov(p, span=TRADING_DAYS)
    else:
        cov = risk_models.CovarianceShrinkage(p).ledoit_wolf()
    cov = risk_models.fix_nonpositive_semidefinite(cov)
    return mu, cov


def _ef(mu, cov, s: Settings) -> EfficientFrontier:
    n = len(mu)
    hi = max(s.max_weight, 1.0 / n + 1e-6)  # keep the problem feasible for small universes
    ef = EfficientFrontier(mu, cov, weight_bounds=(s.min_weight, hi))
    if s.l2_gamma > 0:
        ef.add_objective(objective_functions.L2_reg, gamma=s.l2_gamma)
    return ef


def optimize(p: pd.DataFrame, s: Settings, market: pd.Series | None = None) -> tuple[pd.Series, str]:
    """Return (weights, note). Note explains any fallback taken."""
    tickers = list(p.columns)
    note = ""
    if s.objective == "equal":
        return pd.Series(1 / len(tickers), index=tickers), note
    if s.objective == "hrp":
        hrp = HRPOpt(p.pct_change().dropna())
        w = pd.Series(hrp.optimize())
        return w.clip(upper=1).reindex(tickers).fillna(0), note

    mu, cov = estimate(p, s, market)
    if s.objective == "black_litterman":
        delta = black_litterman.market_implied_risk_aversion(market.reindex(p.index).dropna(), risk_free_rate=s.risk_free) \
            if market is not None else 2.5
        delta = float(np.clip(delta, 1.0, 6.0))
        # Equilibrium prior: returns that would make an equal-weight portfolio optimal (reverse optimisation)
        prior = black_litterman.market_implied_prior_returns(
            pd.Series(1 / len(tickers), index=tickers), delta, cov, risk_free_rate=s.risk_free)
        views = {k: v for k, v in s.views.items() if k in tickers}
        if views:
            conf = [float(np.clip(s.confidences.get(k, 0.5), 0.01, 0.99)) for k in views]
            bl = BlackLittermanModel(cov, pi=prior, absolute_views=views, omega="idzorek", view_confidences=conf)
            mu = bl.bl_returns()
            cov = bl.bl_cov()
        else:
            mu = prior
            note = "No views entered, so the portfolio reflects the equal-weight equilibrium prior."

    ef = _ef(mu, cov, s)
    try:
        if s.objective == "min_vol":
            ef.min_volatility()
        elif s.objective == "target_return":
            ef.efficient_return(s.target)
        elif s.objective == "target_vol":
            ef.efficient_risk(s.target)
        else:
            ef.max_sharpe(risk_free_rate=s.risk_free)
    except Exception:
        ef = _ef(mu, cov, s)
        ef.min_volatility()
        note = ("The requested portfolio was infeasible with these inputs (for example a target above the "
                "highest achievable return, or no asset expected to beat the risk-free rate), so the "
                "minimum-volatility portfolio is shown instead.")
    w = pd.Series(ef.clean_weights(cutoff=1e-4))
    if s.objective == "target_return" and not note:
        achieved = float(w.reindex(mu.index).fillna(0) @ mu)
        if achieved > s.target + 0.005:
            note = (f"Even the lowest-risk portfolio is expected to return {achieved:.1%}, above the "
                    f"{s.target:.1%} target, so the minimum-volatility portfolio is shown.")
    return w / w.sum(), note


def performance(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float) -> dict:
    w = w.reindex(mu.index).fillna(0)
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return {"return": ret, "volatility": vol, "sharpe": (ret - rf) / vol if vol > 0 else np.nan}


def frontier(mu: pd.Series, cov: pd.DataFrame, s: Settings, points: int = 40) -> pd.DataFrame:
    """Long-only efficient frontier under the same weight bounds."""
    ef = _ef(mu, cov, s)
    ef.min_volatility()
    r_min = float(ef.portfolio_performance()[0])
    r_max = float(mu.max())
    rows = []
    for r in np.linspace(r_min, r_max * 0.999, points):
        try:
            e = _ef(mu, cov, s)
            e.efficient_return(r)
            ret, vol, _ = e.portfolio_performance()
            rows.append({"return": ret, "volatility": vol})
        except Exception:
            continue
    return pd.DataFrame(rows).drop_duplicates()


def random_portfolios(mu: pd.Series, cov: pd.DataFrame, n: int = 3000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(mu)) * 0.6, n)
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))
    return pd.DataFrame({"return": ret, "volatility": vol})


def risk_contribution(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    w = w.reindex(cov.index).fillna(0)
    port_var = float(w @ cov @ w)
    return (w * (cov @ w)) / port_var


def metrics(r: pd.Series, rf: float | pd.Series) -> dict:
    """Annualised performance statistics for a daily return series.

    `rf` is an annual risk-free rate, either constant or a daily series of T-bill yields.
    """
    r = r.dropna()
    if r.empty:
        return {}
    rf_daily = (rf.reindex(r.index).ffill().bfill() if isinstance(rf, pd.Series) else pd.Series(rf, index=r.index)) / TRADING_DAYS
    excess = r - rf_daily
    wealth = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    dd = (wealth / wealth.cummax() - 1).min()
    var95 = r.quantile(0.05)
    yearly = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": excess.mean() * TRADING_DAYS / vol if vol else np.nan,
        "Sortino": excess.mean() * TRADING_DAYS / downside if downside else np.nan,
        "Max drawdown": dd,
        "Calmar": cagr / abs(dd) if dd else np.nan,
        "Daily CVaR (95%)": r[r <= var95].mean(),
        "Best year": yearly.max(),
        "Worst year": yearly.min(),
    }


def backtest(prices: pd.DataFrame, tickers: list[str], s: Settings, lookback: int = 3 * TRADING_DAYS,
             rebalance: int = 63, cost_bps: float = 10.0, start: str | None = None,
             market: pd.Series | None = None, fixed: pd.Series | None = None):
    """Walk-forward backtest: re-optimise every `rebalance` days on the trailing `lookback` window.

    Only information available on each rebalance date is used. Weights drift with prices between
    rebalances; trading costs are charged on turnover. If `fixed` weights are given they are
    re-applied at each rebalance instead of optimising (used for benchmarks such as 60/40).
    """
    px = prices[tickers].dropna(how="all")
    first = lookback if start is None else max(lookback, px.index.searchsorted(pd.Timestamp(start)))
    dates = list(range(first, len(px) - 1, rebalance))
    rets = px.pct_change().fillna(0.0)
    out = []
    weights_log = {}
    turnover = []
    current = pd.Series(0.0, index=tickers)
    for k, i in enumerate(dates):
        end = dates[k + 1] if k + 1 < len(dates) else len(px) - 1
        if fixed is not None:
            target = fixed.reindex(tickers).fillna(0)
        else:
            win = px.iloc[i - lookback + 1: i + 1].dropna(axis=1)
            mkt = market.iloc[: i + 1] if market is not None else None
            target, _ = optimize(win, s, mkt)
            target = target.reindex(tickers).fillna(0)
        trade = (target - current).abs().sum()
        if k > 0:  # the initial purchase is not turnover
            turnover.append(trade / 2)
        weights_log[px.index[i]] = target
        seg = rets.iloc[i + 1: end + 1]
        if seg.empty:
            continue
        value = (1 + seg).cumprod().mul(target, axis=1).sum(axis=1)  # weights drift with prices
        seg_r = value.pct_change()
        seg_r.iloc[0] = value.iloc[0] / target.sum() - 1
        seg_r.iloc[0] -= trade * cost_bps / 1e4
        out.append(seg_r)
        drifted = (1 + seg).prod().mul(target)
        current = drifted / drifted.sum()
    series = pd.concat(out) if out else pd.Series(dtype=float)
    years = max(len(series) / TRADING_DAYS, 1e-9)
    return series, pd.DataFrame(weights_log).T, float(np.sum(turnover) / years)
