"""Module 1: Market Data Ingestion - Downloads OHLCV data from Yahoo Finance."""
import os
import yfinance as yf
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def fetch_ticker(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Download OHLCV data for a single ticker."""
    print(f"  [DataIngestion] Fetching {ticker} ({start} → {end})")
    df = yf.download(ticker, start=start, end=end, interval=interval,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    df.index = pd.to_datetime(df.index)
    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]]
    df.dropna(inplace=True)
    return df


def load_all_tickers(tickers, start, end, interval="1d", cache_dir=None):
    """Fetch and cache data for a list of tickers."""
    cache_dir = cache_dir or config.DATA_DIR
    os.makedirs(cache_dir, exist_ok=True)
    data = {}
    for t in tickers:
        cache_file = os.path.join(cache_dir, f"{t}_{start}_{end}.parquet")
        if os.path.exists(cache_file):
            print(f"  [DataIngestion] Loading cached {t}")
            data[t] = pd.read_parquet(cache_file)
        else:
            df = fetch_ticker(t, start, end, interval)
            df.to_parquet(cache_file)
            data[t] = df
    return data
