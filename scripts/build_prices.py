"""Download the price snapshot used by the app.

Writes data/prices.csv (daily total-return-adjusted closes) and data/assets.csv.
Run:  python scripts/build_prices.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START = "2014-01-01"

ASSETS = [
    # ticker, name, asset class, universe
    ("SPY", "US Large Cap Equity", "Equity", "Multi-asset ETFs"),
    ("IWM", "US Small Cap Equity", "Equity", "Multi-asset ETFs"),
    ("EFA", "International Developed Equity", "Equity", "Multi-asset ETFs"),
    ("EEM", "Emerging Markets Equity", "Equity", "Multi-asset ETFs"),
    ("AGG", "US Aggregate Bonds", "Fixed Income", "Multi-asset ETFs"),
    ("TLT", "Long-Term US Treasuries", "Fixed Income", "Multi-asset ETFs"),
    ("TIP", "Inflation-Protected Treasuries", "Fixed Income", "Multi-asset ETFs"),
    ("LQD", "Investment Grade Corporates", "Fixed Income", "Multi-asset ETFs"),
    ("HYG", "High Yield Corporates", "Fixed Income", "Multi-asset ETFs"),
    ("VNQ", "US Real Estate (REITs)", "Real Assets", "Multi-asset ETFs"),
    ("GLD", "Gold", "Real Assets", "Multi-asset ETFs"),
    ("DBC", "Broad Commodities", "Real Assets", "Multi-asset ETFs"),
    ("XLK", "Technology", "Sector", "US sector ETFs"),
    ("XLF", "Financials", "Sector", "US sector ETFs"),
    ("XLV", "Health Care", "Sector", "US sector ETFs"),
    ("XLE", "Energy", "Sector", "US sector ETFs"),
    ("XLY", "Consumer Discretionary", "Sector", "US sector ETFs"),
    ("XLP", "Consumer Staples", "Sector", "US sector ETFs"),
    ("XLI", "Industrials", "Sector", "US sector ETFs"),
    ("XLU", "Utilities", "Sector", "US sector ETFs"),
    ("XLB", "Materials", "Sector", "US sector ETFs"),
    ("XLRE", "Real Estate", "Sector", "US sector ETFs"),
    ("XLC", "Communication Services", "Sector", "US sector ETFs"),
    ("AAPL", "Apple", "Stock", "Mega-cap stocks"),
    ("MSFT", "Microsoft", "Stock", "Mega-cap stocks"),
    ("NVDA", "NVIDIA", "Stock", "Mega-cap stocks"),
    ("AMZN", "Amazon", "Stock", "Mega-cap stocks"),
    ("GOOGL", "Alphabet", "Stock", "Mega-cap stocks"),
    ("META", "Meta Platforms", "Stock", "Mega-cap stocks"),
    ("BRK-B", "Berkshire Hathaway", "Stock", "Mega-cap stocks"),
    ("JPM", "JPMorgan Chase", "Stock", "Mega-cap stocks"),
    ("V", "Visa", "Stock", "Mega-cap stocks"),
    ("UNH", "UnitedHealth", "Stock", "Mega-cap stocks"),
    ("JNJ", "Johnson & Johnson", "Stock", "Mega-cap stocks"),
    ("XOM", "Exxon Mobil", "Stock", "Mega-cap stocks"),
    ("PG", "Procter & Gamble", "Stock", "Mega-cap stocks"),
    ("HD", "Home Depot", "Stock", "Mega-cap stocks"),
    ("COST", "Costco", "Stock", "Mega-cap stocks"),
    ("LLY", "Eli Lilly", "Stock", "Mega-cap stocks"),
    ("WMT", "Walmart", "Stock", "Mega-cap stocks"),
    ("KO", "Coca-Cola", "Stock", "Mega-cap stocks"),
    ("CAT", "Caterpillar", "Stock", "Mega-cap stocks"),
    ("NEE", "NextEra Energy", "Stock", "Mega-cap stocks"),
]


def main():
    DATA.mkdir(exist_ok=True)
    tickers = [a[0] for a in ASSETS]
    px = yf.download(tickers, start=START, auto_adjust=True, progress=False)["Close"]
    px = px[tickers].dropna(how="all")
    missing = [t for t in tickers if px[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No data for {missing}")
    px.round(4).to_csv(DATA / "prices.csv", index_label="date")
    # 13-week T-bill yield (annual %, quoted) for a time-varying risk-free rate
    irx = yf.download("^IRX", start=START, progress=False)["Close"].squeeze()
    (irx / 100).reindex(px.index).ffill().bfill().round(5).to_csv(DATA / "tbill.csv", index_label="date", header=["yield"])
    pd.DataFrame(ASSETS, columns=["ticker", "name", "asset_class", "universe"]).to_csv(DATA / "assets.csv", index=False)
    meta = {"as_of": str(px.index.max().date()), "start": str(px.index.min().date()), "built_on": str(date.today()),
            "source": "Yahoo Finance (split- and dividend-adjusted closes)"}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=2))
    print(meta, px.shape)
    print(px.apply(lambda s: s.first_valid_index()).astype(str).value_counts().head())


if __name__ == "__main__":
    main()
