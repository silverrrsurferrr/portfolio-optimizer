"""Portfolio Optimizer & Walk-Forward Backtester."""

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pypfopt import DiscreteAllocation

import portfolio as pf

st.set_page_config(page_title="Portfolio Optimizer", page_icon="📈", layout="wide")

NAVY, TEAL, GREY, RED, GOLD = "#1f3b73", "#2a9d8f", "#8d99ae", "#c8553d", "#e9c46a"
CLASS_COLORS = {"Equity": NAVY, "Fixed Income": TEAL, "Real Assets": GOLD, "Sector": "#457b9d", "Stock": "#6d597a"}
STRESS = {
    "Q4 2018 sell-off": ("2018-10-03", "2018-12-24"),
    "COVID crash (2020)": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-01-03", "2022-10-12"),
    "2023 regional bank stress": ("2023-03-08", "2023-03-15"),
    "April 2025 tariff shock": ("2025-04-02", "2025-04-08"),
}


@st.cache_data
def get_data():
    return pf.load()


prices, assets, meta, tbill = get_data()
names = dict(zip(assets.ticker, assets.name))
classes = dict(zip(assets.ticker, assets.asset_class))
label = lambda t: f"{t} · {names.get(t, t)}"  # noqa: E731


def md(text):
    """Markdown with literal dollar signs (Streamlit treats $...$ as LaTeX)."""
    st.markdown(text.replace("$", "\\$"))


def settings_key(s: pf.Settings) -> str:
    return json.dumps(s.__dict__, sort_keys=True, default=str)


@st.cache_data(show_spinner=False)
def run_optimize(tickers: tuple, lookback_years: int, key: str):
    s = pf.Settings(**json.loads(key))
    win = pf.window(prices, list(tickers), days=lookback_years * pf.TRADING_DAYS)
    w, note = pf.optimize(win, s, prices["SPY"])
    mu, cov = pf.estimate(win, s, prices["SPY"])
    return win.columns.tolist(), w, note, mu, cov


@st.cache_data(show_spinner=False)
def run_frontier(tickers: tuple, lookback_years: int, key: str):
    s = pf.Settings(**json.loads(key))
    _, _, _, mu, cov = run_optimize(tickers, lookback_years, key)
    return pf.frontier(mu, cov, s), pf.random_portfolios(mu, cov)


@st.cache_data(show_spinner=False)
def run_backtest(tickers: tuple, lookback_years: int, key: str, rebalance: int, cost: float):
    s = pf.Settings(**json.loads(key))
    lb = lookback_years * pf.TRADING_DAYS
    strat, wlog, to = pf.backtest(prices, list(tickers), s, lookback=lb, rebalance=rebalance,
                                  cost_bps=cost, market=prices["SPY"])
    start = strat.index[0] if len(strat) else None
    ew, _, ew_to = pf.backtest(prices, list(tickers), pf.Settings(objective="equal"), lookback=lb,
                               rebalance=rebalance, cost_bps=cost)
    sixty, _, sixty_to = pf.backtest(prices, ["SPY", "AGG"], pf.Settings(), lookback=lb, rebalance=rebalance,
                              cost_bps=cost, fixed=pd.Series({"SPY": 0.6, "AGG": 0.4}))
    spy = prices["SPY"].pct_change()
    df = pd.DataFrame({"Optimized strategy": strat, "Equal weight (1/N)": ew, "60/40 (SPY/AGG)": sixty,
                       "S&P 500 (SPY)": spy}).loc[start:].dropna()
    return df, wlog, (to, ew_to, sixty_to)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Investment universe")
    presets = ["Multi-asset ETFs", "US sector ETFs", "Mega-cap stocks", "Custom mix"]
    preset = st.selectbox("Starting universe", presets)
    default = assets.ticker.tolist()[:12] if preset == "Custom mix" else assets[assets.universe == preset].ticker.tolist()
    tickers = st.multiselect("Assets", assets.ticker.tolist(), default=default, format_func=label, key=f"assets_{preset}")
    if len(tickers) < 3:
        st.warning("Choose at least three assets.")
        st.stop()

    st.header("2 · Objective")
    obj_label = st.selectbox("Optimise for", list(pf.OBJECTIVES))
    objective = pf.OBJECTIVES[obj_label]
    target = None
    if objective == "target_return":
        target = st.slider("Target annual return", 0.02, 0.30, 0.08, 0.005, format="%.3f")
    elif objective == "target_vol":
        target = st.slider("Target annual volatility", 0.03, 0.40, 0.10, 0.005, format="%.3f")

    st.header("3 · Assumptions")
    lookback = st.select_slider("Estimation window (years)", [1, 2, 3, 5, 7], value=3)
    ret_model = pf.RETURN_MODELS[st.selectbox("Expected returns", list(pf.RETURN_MODELS))]
    risk_model = pf.RISK_MODELS[st.selectbox("Risk model", list(pf.RISK_MODELS))]
    max_w = st.slider("Max weight per asset", 0.05, 1.0, 0.35, 0.05)
    l2 = st.slider("Diversification penalty (L2)", 0.0, 1.0, 0.0, 0.05,
                   help="Penalises concentrated portfolios; higher values spread weight across more assets.")
    rf_now = float(tbill.iloc[-1])
    rf = st.number_input("Risk-free rate", 0.0, 0.10, round(rf_now, 4), 0.0025, format="%.4f",
                         help=f"Defaults to the current 13-week T-bill yield ({rf_now:.2%}).")
    capital = st.number_input("Portfolio value ($)", 1_000, 100_000_000, 100_000, 5_000)
    st.divider()
    st.caption(f"Prices through **{meta['as_of']}** · {meta['source']}. For education only; not investment advice.")

views, confidences = {}, {}
if objective == "black_litterman":
    with st.expander("Black-Litterman views", expanded=True):
        st.markdown("Enter an expected annual return for any asset you have a view on, and how confident you are. "
                    "Assets without a view take the equilibrium (equal-weight implied) return.")
        seed = pd.DataFrame({"Asset": tickers[:2], "Expected return": [0.10, 0.03], "Confidence": [0.6, 0.4]})
        edited = st.data_editor(seed, num_rows="dynamic", width="stretch", column_config={
            "Asset": st.column_config.SelectboxColumn(options=tickers, required=True),
            "Expected return": st.column_config.NumberColumn(format="%.3f", min_value=-0.5, max_value=1.0),
            "Confidence": st.column_config.NumberColumn(format="%.2f", min_value=0.01, max_value=0.99),
        })
        for _, row in edited.dropna().iterrows():
            views[row["Asset"]] = float(row["Expected return"])
            confidences[row["Asset"]] = float(row["Confidence"])

settings = pf.Settings(objective=objective, return_model=ret_model, risk_model=risk_model, max_weight=max_w,
                       risk_free=rf, l2_gamma=l2, target=target, views=views, confidences=confidences)
key = settings_key(settings)
with st.spinner("Optimising…"):
    used, w, note, mu, cov = run_optimize(tuple(tickers), lookback, key)
dropped = sorted(set(tickers) - set(used))
perf = pf.performance(w, mu, cov, rf)
held = w[w > 1e-4].sort_values(ascending=False)

# ---------------------------------------------------------------- header
st.title("Portfolio Optimizer & Backtester")
st.markdown(f"**{obj_label}** portfolio across **{len(used)} assets**, estimated on the last **{lookback} years** of "
            "daily returns, then tested out of sample with a walk-forward backtest.")
if note:
    st.info(note)
if dropped:
    st.caption(f"Excluded for lack of {lookback}-year history: {', '.join(dropped)}")
k = st.columns(5)
k[0].metric("Expected return", f"{perf['return']:.1%}", help="Annualised, from the chosen return model (in-sample)")
k[1].metric("Volatility", f"{perf['volatility']:.1%}")
k[2].metric("Sharpe ratio", f"{perf['sharpe']:.2f}", help=f"Excess return over {rf:.2%} risk-free ÷ volatility")
k[3].metric("Holdings", f"{len(held)}")
k[4].metric("Effective # of assets", f"{1 / (w ** 2).sum():.1f}", help="1 ÷ Σ weight². Equals the number of assets for an equal-weight portfolio.")

tab_opt, tab_bt, tab_risk, tab_trade, tab_method = st.tabs(
    ["Optimal portfolio", "Backtest", "Risk & stress tests", "Trade list", "Methodology"])

# ---------------------------------------------------------------- optimal portfolio
with tab_opt:
    left, right = st.columns([2, 3])
    with left:
        bars = held.rename("weight").to_frame()
        bars["asset"] = [label(t) for t in bars.index]
        bars["class"] = [classes.get(t, "Other") for t in bars.index]
        fig = px.bar(bars[::-1], x="weight", y="asset", color="class", orientation="h",
                     color_discrete_map=CLASS_COLORS, text=bars[::-1]["weight"].map("{:.1%}".format))
        fig.update_layout(title="Allocation", xaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None,
                          legend_title=None, height=max(320, 32 * len(bars) + 120), legend=dict(orientation="h", y=-0.15),
                          yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig, width="stretch")
    with right:
        with st.spinner("Tracing the efficient frontier…"):
            fr, cloud = run_frontier(tuple(tickers), lookback, settings_key(pf.Settings(
                return_model=ret_model, risk_model=risk_model, max_weight=max_w, risk_free=rf)))
        cloud["sharpe"] = (cloud["return"] - rf) / cloud["volatility"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cloud.volatility, y=cloud["return"], mode="markers", name="Random portfolios",
                                 marker=dict(size=4, color=cloud.sharpe, colorscale="Blues", opacity=0.5, showscale=False),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fr.volatility, y=fr["return"], mode="lines", name="Efficient frontier",
                                 line=dict(color=NAVY, width=3)))
        vols = np.sqrt(np.diag(cov))
        fig.add_trace(go.Scatter(x=vols, y=mu.values, mode="markers+text", text=mu.index, name="Individual assets",
                                 textposition="top center", marker=dict(color=GREY, size=8)))
        ew = pd.Series(1 / len(mu), index=mu.index)
        ep = pf.performance(ew, mu, cov, rf)
        fig.add_trace(go.Scatter(x=[ep["volatility"]], y=[ep["return"]], mode="markers", name="Equal weight",
                                 marker=dict(symbol="diamond", size=13, color=GOLD, line=dict(color="black", width=1))))
        fig.add_trace(go.Scatter(x=[perf["volatility"]], y=[perf["return"]], mode="markers", name="Selected portfolio",
                                 marker=dict(symbol="star", size=20, color=RED, line=dict(color="black", width=1))))
        if perf["sharpe"] > 0:
            xs = np.linspace(0, max(vols.max(), perf["volatility"]) * 1.05, 20)
            fig.add_trace(go.Scatter(x=xs, y=rf + perf["sharpe"] * xs, mode="lines", name="Capital allocation line",
                                     line=dict(color=RED, dash="dot", width=1)))
        fig.update_layout(title="Risk vs. expected return", xaxis_title="Annual volatility", yaxis_title="Expected annual return",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=520, legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig, width="stretch")

    rc = pf.risk_contribution(w, cov)
    table = pd.DataFrame({
        "Asset": [names.get(t, t) for t in mu.index], "Class": [classes.get(t) for t in mu.index],
        "Weight": w.reindex(mu.index).fillna(0) * 100, "Expected return": mu * 100,
        "Volatility": vols * 100, "Share of portfolio risk": rc * 100,
    }, index=mu.index).sort_values("Weight", ascending=False)
    st.dataframe(table, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.1f%%") for c in
        ("Weight", "Expected return", "Volatility", "Share of portfolio risk")})
    top = rc.sort_values(ascending=False)
    md(f"**Read-out.** The {obj_label.lower()} portfolio expects **{perf['return']:.1%}** a year at **{perf['volatility']:.1%}** "
       f"volatility (Sharpe {perf['sharpe']:.2f}), versus {ep['return']:.1%} / {ep['volatility']:.1%} (Sharpe {ep['sharpe']:.2f}) for "
       f"equal weight. **{names.get(top.index[0])}** is {w.get(top.index[0], 0):.0%} of capital but **{top.iloc[0]:.0%} of risk**. "
       "These are *in-sample* estimates: see the Backtest tab for how the method has performed on data it had not seen.")

# ---------------------------------------------------------------- backtest
with tab_bt:
    st.markdown("Every rebalance date, the optimiser is re-run using **only the trailing estimation window available at that "
                "time**. The portfolio is held (weights drift with prices) until the next rebalance, and trading costs are "
                "charged on turnover. This shows whether the optimisation adds value on data it had not seen.")
    c1, c2 = st.columns(2)
    freq = c1.selectbox("Rebalance", ["Monthly", "Quarterly", "Semi-annually", "Annually"], index=1)
    reb = {"Monthly": 21, "Quarterly": 63, "Semi-annually": 126, "Annually": 252}[freq]
    cost = c2.slider("Trading cost (basis points per $ traded)", 0, 50, 10)
    with st.spinner("Running walk-forward backtest…"):
        bt, wlog, turnovers = run_backtest(tuple(tickers), lookback, key, reb, cost)
    if bt.empty or len(bt) < 252:
        st.warning("Not enough history for a backtest with this estimation window. Shorten the window or drop recently listed assets.")
    else:
        growth = (1 + bt).cumprod() * 10_000
        fig = px.line(growth, color_discrete_sequence=[RED, GOLD, TEAL, GREY])
        fig.update_layout(title=f"Growth of $10,000 ({bt.index[0]:%b %Y} – {bt.index[-1]:%b %Y})", yaxis_title=None,
                          xaxis_title=None, legend_title=None, yaxis_tickprefix="$", height=420, legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")
        stats = pd.DataFrame({c: pf.metrics(bt[c], tbill) for c in bt.columns}).T
        stats["Annual turnover"] = [*turnovers, 0.0]
        pct_cols = ["CAGR", "Volatility", "Max drawdown", "Daily CVaR (95%)", "Best year", "Worst year", "Annual turnover"]
        stats[pct_cols] *= 100
        st.dataframe(stats, width="stretch", column_config={
            **{c: st.column_config.NumberColumn(format="%.1f%%") for c in pct_cols},
            **{c: st.column_config.NumberColumn(format="%.2f") for c in ("Sharpe", "Sortino", "Calmar")}})
        realised = stats.loc["Optimized strategy", "Sharpe"]
        ew_sh = stats.loc["Equal weight (1/N)", "Sharpe"]
        verdict = "beat" if realised > ew_sh else "trailed"
        md(f"**Read-out.** Today's in-sample Sharpe ratio estimate is **{perf['sharpe']:.2f}**; the same method, run walk-forward, "
           f"delivered **{realised:.2f}** and **{verdict}** the naive equal-weight portfolio ({ew_sh:.2f}). "
           + ("The gap between promised and realised performance is estimation error: historical average returns are a noisy "
              "guide to future returns, and an optimiser concentrates in whatever looked best. Shrinkage, weight caps, the L2 "
              "penalty and risk-based methods (minimum volatility, HRP) are the usual defences."
              if realised < perf["sharpe"] - 0.2 else ""))

        dd = growth / growth.cummax() - 1
        fig = px.area(dd[["Optimized strategy", "60/40 (SPY/AGG)"]], color_discrete_sequence=[RED, TEAL])
        fig.update_layout(title="Drawdown from previous peak", yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None,
                          legend_title=None, height=300)
        fig.update_traces(stackgroup=None, fill="tozeroy")
        st.plotly_chart(fig, width="stretch")

        if len(wlog) > 1:
            wl = wlog.loc[:, (wlog > 1e-3).any()].copy()
            wl.index = pd.to_datetime(wl.index)
            fig = px.area(wl, labels={"value": "Weight", "index": ""})
            fig.update_layout(title="Allocation at each rebalance", yaxis_tickformat=".0%", xaxis_title=None,
                              legend_title=None, height=380)
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- risk
with tab_risk:
    c1, c2 = st.columns(2)
    win = pf.window(prices, used, days=lookback * pf.TRADING_DAYS)
    corr = win.pct_change().corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".1f", aspect="auto")
    fig.update_layout(title=f"Correlation of daily returns (last {lookback} years)", height=520, coloraxis_showscale=False)
    c1.plotly_chart(fig, width="stretch")

    rcd = pd.DataFrame({"Capital": w.reindex(mu.index).fillna(0), "Risk": rc}).loc[held.index]
    fig = go.Figure([
        go.Bar(y=rcd.index[::-1], x=rcd["Capital"][::-1], name="Share of capital", orientation="h", marker_color=GREY),
        go.Bar(y=rcd.index[::-1], x=rcd["Risk"][::-1], name="Share of risk", orientation="h", marker_color=RED),
    ])
    fig.update_layout(title="Capital allocation vs. risk contribution", barmode="group", xaxis_tickformat=".0%",
                      height=520, legend=dict(orientation="h", y=-0.12))
    c2.plotly_chart(fig, width="stretch")

    daily = win.pct_change().dropna() @ w.reindex(win.columns).fillna(0)
    var95, cvar95 = -daily.quantile(0.05), -daily[daily <= daily.quantile(0.05)].mean()
    m = st.columns(3)
    m[0].metric("1-day 95% VaR", f"${var95 * capital:,.0f}", f"{var95:.2%} of portfolio", delta_color="off", delta_arrow="off",
                help="Historical simulation: the loss exceeded on 5% of days in the estimation window")
    m[1].metric("1-day 95% CVaR", f"${cvar95 * capital:,.0f}", f"{cvar95:.2%} of portfolio", delta_color="off", delta_arrow="off",
                help="Average loss on the worst 5% of days")
    m[2].metric("Worst day in window", f"${-daily.min() * capital:,.0f}", f"{daily.min():.2%}", delta_color="off", delta_arrow="off")

    st.subheader("Historical stress tests")
    st.caption("What today's weights would have returned in past market shocks (assets without data in a period are excluded and the rest re-weighted).")
    rows = []
    for name, (a, b) in STRESS.items():
        seg = prices.loc[a:b, used]
        if len(seg) < 2:
            continue
        r = seg.iloc[-1] / seg.iloc[0] - 1
        wa = w.reindex(r.dropna().index).fillna(0)
        port = float((wa / wa.sum() * r.dropna()).sum()) if wa.sum() > 0 else np.nan
        spy = prices.loc[a:b, "SPY"]
        rows.append({"Scenario": name, "Period": f"{pd.Timestamp(a):%d %b %Y} – {pd.Timestamp(b):%d %b %Y}",
                     "Portfolio": port * 100, "S&P 500": (spy.iloc[-1] / spy.iloc[0] - 1) * 100, "P&L on portfolio": port * capital})
    st.dataframe(pd.DataFrame(rows).set_index("Scenario"), width="stretch", column_config={
        "Portfolio": st.column_config.NumberColumn(format="%.1f%%"),
        "S&P 500": st.column_config.NumberColumn(format="%.1f%%"),
        "P&L on portfolio": st.column_config.NumberColumn(format="accounting")})

# ---------------------------------------------------------------- trade list
with tab_trade:
    latest = prices[used].iloc[-1]
    da = DiscreteAllocation(held.to_dict(), latest[held.index], total_portfolio_value=capital)
    alloc, leftover = da.greedy_portfolio()
    trades = pd.DataFrame({"Shares": pd.Series(alloc)}).reindex(held.index).fillna(0).astype(int)
    trades.insert(0, "Asset", [names.get(t, t) for t in trades.index])
    trades["Price"] = latest[trades.index]
    trades["Value"] = trades["Shares"] * trades["Price"]
    trades["Actual weight"] = trades["Value"] / capital * 100
    trades["Target weight"] = held * 100
    md(f"Whole-share orders to build the portfolio with **${capital:,.0f}**, using closing prices on {meta['as_of']}. "
       f"Uninvested cash: **${leftover:,.2f}**.")
    st.dataframe(trades, width="stretch", column_config={
        "Price": st.column_config.NumberColumn(format="$%.2f"), "Value": st.column_config.NumberColumn(format="$%.0f"),
        "Actual weight": st.column_config.NumberColumn(format="%.1f%%"),
        "Target weight": st.column_config.NumberColumn(format="%.1f%%")})
    st.download_button("Download trade list (CSV)", trades.to_csv().encode(), "trade_list.csv")

# ---------------------------------------------------------------- methodology
with tab_method:
    st.markdown("""
### Models
| Component | Options | Notes |
|---|---|---|
| **Expected returns** | Historical mean · exponentially weighted mean · CAPM | CAPM uses each asset's beta to the S&P 500 and is the most stable of the three |
| **Risk model** | Ledoit-Wolf shrinkage · sample covariance · exponentially weighted | Shrinkage pulls extreme correlations toward a structured target, reducing estimation error |
| **Mean-variance** | Max Sharpe · min volatility · target return · target volatility | Long-only, with per-asset weight caps and an optional L2 diversification penalty |
| **Hierarchical risk parity** | | Clusters assets by correlation and splits risk down the tree; needs no return forecasts |
| **Black-Litterman** | Equal-weight equilibrium prior + your views | View uncertainty set by Idzorek's method from your stated confidence |

Optimisation uses [PyPortfolioOpt](https://github.com/PyPortfolio/PyPortfolioOpt) (convex solvers via cvxpy).

### Backtest design
* **Walk-forward, no look-ahead:** each rebalance uses only prices up to that date.
* Weights **drift** with prices between rebalances; **trading costs** are charged on one-way turnover.
* Benchmarks: equal weight across the same assets on the same schedule, a 60/40 SPY/AGG portfolio, and buy-and-hold SPY.
* Sharpe and Sortino ratios use the **actual 13-week T-bill yield** each day, not a constant rate.

### Limitations
* Prices are total-return adjusted (dividends reinvested); taxes are ignored.
* The asset list is fixed today, so the stock universe has survivorship bias (today's mega-caps were not all mega-caps in 2017).
* VaR and stress tests use historical data and say nothing about scenarios that have not happened before.
* For education and portfolio demonstration only; **not investment advice**.
""")
