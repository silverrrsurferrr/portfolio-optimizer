# Portfolio Optimizer & Walk-Forward Backtester

**An interactive tool that builds optimal portfolios with six institutional methods, then tests whether those methods actually work on data they have not seen.**

**[▶ Open the live app](https://portfolio-optimizer-backtester.streamlit.app)** · Built with Python, Streamlit, Plotly and [PyPortfolioOpt](https://github.com/PyPortfolio/PyPortfolioOpt)

![Optimal portfolio](docs/optimal-portfolio.png)

---

## Executive summary

**Business question.** *Does mathematical portfolio optimization deliver better risk-adjusted returns than simple rules of thumb, and if so, which version should an investor use?*

Mean-variance optimization is the textbook answer to asset allocation, but it is famously sensitive to its inputs. This app lets a user build a portfolio from 43 ETFs and stocks with any of six methods, then runs a **walk-forward backtest**: every quarter since 2017 it re-optimizes using only the data available at the time, and compares the result with equal weighting, a 60/40 portfolio and the S&P 500.

**Key findings** (walk-forward backtest, Jan 2017 – Dec 2026, 3-year estimation window, quarterly rebalancing, 10 bp trading costs):

1. **Textbook optimization overpromises and underdelivers.** Max-Sharpe portfolios built on historical average returns trailed simple equal weighting in **all three universes**:

   | Sharpe ratio | Max Sharpe (historical mean) | Equal weight | Turnover multiple |
   |---|---|---|---|
   | Multi-asset ETFs | 0.37 | **0.47** | 9x |
   | US sector ETFs | 0.44 | **0.60** | 10x |
   | Mega-cap stocks | 0.95 | **1.14** | 6x |

   The same method promises an in-sample Sharpe ratio of roughly 1.0–2.0 today, two to three times what it has delivered. This is estimation error: the optimizer concentrates in whatever performed best recently, and past returns are a noisy forecast.
2. **Better inputs close most of the gap at a fraction of the trading.** Swapping historical means for **CAPM-implied returns** and adding an **L2 diversification penalty** raised the realized Sharpe ratio in every universe (0.37 → 0.45, 0.44 → 0.60, 0.95 → 1.08). It also cut turnover by **81–89%**. In sector ETFs it matched equal weight exactly (0.60 vs 0.60).
3. **"Low risk" was not low risk in 2022.** The minimum-volatility multi-asset portfolio ran at 5% annual volatility yet fell **15% peak-to-trough**, three times its volatility, because it leaned on bonds just before the fastest rate-hiking cycle in decades. With T-bills now yielding over 4%, its realized Sharpe ratio was 0.13. A plain **60/40 portfolio (Sharpe 0.63) beat every optimized multi-asset strategy** over the period.
4. **Recommendation.** For an investor or advisor choosing a process: start from equal weight or a strategic 60/40. Use optimization only with **shrunk inputs** (CAPM returns, Ledoit-Wolf covariance), **weight caps** and a **diversification penalty**, and judge any model by walk-forward results rather than by its in-sample efficient frontier.

<details>
<summary>Full results table (all strategies × universes)</summary>

| Universe | Strategy | CAGR | Volatility | Sharpe | Max drawdown | Annual turnover |
|---|---|---|---|---|---|---|
| Multi-asset ETFs | Max Sharpe (historical mean) | 6.1% | 11.1% | 0.37 | −19.6% | 73% |
| | Max Sharpe (CAPM + L2) | 8.8% | 16.4% | 0.45 | −34.7% | 9% |
| | Minimum volatility | 3.0% | 5.0% | 0.13 | −14.5% | 9% |
| | Hierarchical risk parity | 3.9% | 5.9% | 0.25 | −17.4% | 19% |
| | Equal weight | 6.8% | 9.6% | 0.47 | −20.8% | 8% |
| US sector ETFs | Max Sharpe (historical mean) | 9.2% | 18.1% | 0.44 | −32.6% | 112% |
| | Max Sharpe (CAPM + L2) | 12.4% | 18.0% | 0.60 | −36.6% | 12% |
| | Minimum volatility | 8.7% | 15.0% | 0.47 | −34.8% | 24% |
| | Hierarchical risk parity | 11.0% | 15.9% | 0.58 | −34.7% | 43% |
| | Equal weight | 12.0% | 17.0% | 0.60 | −36.4% | 11% |
| Mega-cap stocks* | Max Sharpe (historical mean) | 23.3% | 21.9% | 0.95 | −28.4% | 97% |
| | Max Sharpe (CAPM + L2) | 22.7% | 18.3% | 1.08 | −29.0% | 19% |
| | Minimum volatility | 14.0% | 15.0% | 0.78 | −32.7% | 37% |
| | Hierarchical risk parity | 18.4% | 15.4% | 1.01 | −28.0% | 42% |
| | Equal weight | 22.7% | 17.0% | 1.14 | −28.3% | 17% |
| Benchmarks | 60/40 SPY/AGG | 9.3% | 11.2% | 0.63 | −21.0% | 6% |
| | S&P 500 (SPY) | 14.0% | 18.2% | 0.67 | −33.7% | 0% |

*Sharpe ratios use the daily 13-week T-bill yield. \*The stock universe is today's mega-caps, so its absolute returns carry survivorship bias; the comparison between methods is still like-for-like.*
</details>

---

## What the tool does

| Tab | What it answers |
|---|---|
| **Optimal portfolio** | Allocation by asset class; efficient frontier with 3,000 random portfolios, individual assets, equal weight and the capital allocation line; expected return, volatility and share of risk per asset |
| **Backtest** | Walk-forward growth of $10,000 against equal weight, 60/40 and the S&P 500; CAGR, Sharpe, Sortino, Calmar, drawdown, CVaR and turnover; drawdown chart; allocation at each rebalance |
| **Risk & stress tests** | Correlation heatmap; capital vs. risk contribution; 1-day 95% VaR and CVaR in dollars; how today's portfolio would have fared in the Q4 2018 sell-off, the COVID crash, the 2022 rate shock, the 2023 bank stress and the April 2025 tariff shock |
| **Trade list** | Whole-share orders to implement the portfolio for any dollar amount, with leftover cash; CSV export |
| **Methodology** | Models, backtest design and limitations |

**Controls:** three preset universes (multi-asset ETFs, US sector ETFs, mega-cap stocks) or a custom mix. Six objectives: max Sharpe, min volatility, target return, target volatility, hierarchical risk parity, and Black-Litterman with your own views and confidence levels. Also selectable: three expected-return models, three risk models, a 1–7 year estimation window, per-asset weight caps, an L2 diversification penalty and the risk-free rate.

![Backtest](docs/backtest.png)
![Risk](docs/risk.png)

---

## Approach

* **Optimization:** PyPortfolioOpt's convex mean-variance solver (cvxpy). Long-only, with weight bounds and an optional L2 penalty. HRP clusters assets by correlation and needs no return forecasts. Black-Litterman blends an equilibrium prior (the returns that make an equal-weight portfolio optimal, found by reverse optimization) with user views, using Idzorek's method to turn stated confidence into view uncertainty.
* **Backtest:** each rebalance date uses only the trailing window available then (a unit test shocks future prices and checks that earlier decisions don't change). Weights drift with prices between rebalances, and costs are charged on one-way turnover.
* **Robustness:** when an objective is infeasible (a volatility target below the minimum achievable, or no asset expected to beat cash), the app says so and falls back to minimum volatility instead of failing. Assets without full history in the window, such as XLC (listed 2018), are excluded and reported.
* **Data:** split- and dividend-adjusted daily prices from Yahoo Finance since 2014, plus the 13-week T-bill yield, stored as a snapshot so the app loads instantly (`scripts/build_prices.py` refreshes it).

## Limitations

* Past performance over one decade (2017–2026) is one sample path. A rising-rate regime in 2022 dominates the bond results.
* The stock universe has survivorship bias; taxes and bid-ask spreads beyond the flat cost are ignored.
* VaR and stress tests are historical; they cannot capture shocks without precedent.
* For education and portfolio demonstration; **not investment advice**.

---

## Run it locally

```bash
git clone https://github.com/silverrrsurferrr/portfolio-optimizer.git
cd portfolio-optimizer
pip install -r requirements.txt
streamlit run app.py
```

Refresh prices with `pip install -r scripts/requirements-build.txt && python scripts/build_prices.py`. Run the tests with `pip install pytest && pytest`.

## Project structure

```
app.py                   Streamlit UI (five tabs)
portfolio.py             estimation, optimization, frontier, risk contribution, walk-forward backtest, metrics
scripts/build_prices.py  price and T-bill snapshot from Yahoo Finance
data/                    prices.csv, tbill.csv, assets.csv, meta.json
tests/test_portfolio.py  weight validity, no look-ahead, backtest accounting, metrics
```

## Skills demonstrated

Modern portfolio theory and its limits · Black-Litterman and hierarchical risk parity · out-of-sample testing and look-ahead bias control · risk measurement (VaR, CVaR, drawdown, risk contribution, stress testing) · Python (pandas, NumPy, cvxpy) · data visualization · translating quantitative results into an investment recommendation
