import yfinance as yf
import pandas as pd


def download_data(stock_ticker, etf_ticker, inclusion_date, window_days):
    t_star  = pd.Timestamp(inclusion_date)
    t_start = t_star - pd.DateOffset(days=int(window_days * 1.8))
    t_end   = t_star + pd.DateOffset(days=int(window_days * 1.8))

    raw = yf.download(
        [stock_ticker, etf_ticker],
        start=t_start,
        end=t_end,
        auto_adjust=True,
        progress=False
    )["Close"]

    if isinstance(raw, pd.Series):
        raise ValueError("Only one ticker was returned. Check ticker symbols.")

    raw = raw.rename(columns={stock_ticker: "Stock", etf_ticker: "ETF"}).dropna()

    missing_cols = {"Stock", "ETF"} - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns after download: {missing_cols}")

    return raw, t_star
