import numpy as np
import pandas as pd
import pytest

import portfolio as pf


@pytest.fixture(scope="module")
def data():
    prices, assets, meta, tbill = pf.load()
    tickers = assets[assets.universe == "Multi-asset ETFs"].ticker.tolist()
    return prices, tickers, tbill


@pytest.mark.parametrize("objective", list(pf.OBJECTIVES.values()))
def test_weights_are_valid(data, objective):
    prices, tickers, _ = data
    s = pf.Settings(objective=objective, target=0.07 if objective == "target_return" else 0.08,
                    views={"SPY": 0.09}, confidences={"SPY": 0.5})
    w, _ = pf.optimize(pf.window(prices, tickers), s, prices["SPY"])
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-8).all()
    if objective not in ("hrp", "equal"):
        assert w.max() <= s.max_weight + 1e-4


def test_max_sharpe_beats_equal_weight_in_sample(data):
    prices, tickers, _ = data
    win = pf.window(prices, tickers)
    s = pf.Settings()
    mu, cov = pf.estimate(win, s)
    w, _ = pf.optimize(win, s)
    ew = pd.Series(1 / len(mu), index=mu.index)
    assert pf.performance(w, mu, cov, s.risk_free)["sharpe"] >= pf.performance(ew, mu, cov, s.risk_free)["sharpe"]


def test_risk_contributions_sum_to_one(data):
    prices, tickers, _ = data
    win = pf.window(prices, tickers)
    _, cov = pf.estimate(win, pf.Settings())
    w = pd.Series(1 / len(cov), index=cov.index)
    assert pf.risk_contribution(w, cov).sum() == pytest.approx(1.0)


def test_buy_and_hold_backtest_matches_price_return(data):
    prices, _, _ = data
    r, _, _ = pf.backtest(prices, ["SPY"], pf.Settings(), cost_bps=0, fixed=pd.Series({"SPY": 1.0}))
    expected = prices["SPY"].loc[r.index[-1]] / prices["SPY"].loc[:r.index[0]].iloc[-2] - 1
    assert (1 + r).prod() - 1 == pytest.approx(expected, rel=1e-6)


def test_backtest_has_no_lookahead(data):
    """Weights chosen on a rebalance date must not change if later prices change."""
    prices, tickers, _ = data
    s = pf.Settings(objective="min_vol")
    _, w1, _ = pf.backtest(prices, tickers, s, rebalance=252)
    shocked = prices.copy()
    shocked.iloc[-100:] *= 3
    _, w2, _ = pf.backtest(shocked, tickers, s, rebalance=252)
    first = w1.index[0]
    pd.testing.assert_series_equal(w1.loc[first], w2.loc[first])


def test_metrics_on_constant_return():
    r = pd.Series(0.0004, index=pd.bdate_range("2020-01-01", periods=252))
    m = pf.metrics(r, 0.0)
    assert m["CAGR"] == pytest.approx(1.0004 ** 252 - 1)
    assert m["Max drawdown"] == 0
