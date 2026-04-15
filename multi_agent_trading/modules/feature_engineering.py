"""
Module 3: Feature Engineering
Computes RSI, MACD, SMA, EMA, Bollinger Bands, log returns, rolling volatility.
"""
import numpy as np
import pandas as pd
import ta
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all technical indicators to OHLCV dataframe."""
    df = df.copy()
    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    vol   = df["volume"]

    # ── RSI ──────────────────────────────────────────────────────────────────
    df["rsi"] = ta.momentum.RSIIndicator(close, window=config.RSI_PERIOD).rsi()

    # ── MACD ─────────────────────────────────────────────────────────────────
    macd = ta.trend.MACD(close, window_fast=config.MACD_FAST,
                          window_slow=config.MACD_SLOW,
                          window_sign=config.MACD_SIGNAL)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()

    # ── Moving Averages ───────────────────────────────────────────────────────
    df["sma_short"] = ta.trend.SMAIndicator(close, window=config.SMA_SHORT).sma_indicator()
    df["sma_long"]  = ta.trend.SMAIndicator(close, window=config.SMA_LONG).sma_indicator()
    df["ema"]       = ta.trend.EMAIndicator(close, window=config.EMA_PERIOD).ema_indicator()

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(close, window=config.BB_PERIOD, window_dev=config.BB_STD)
    df["bb_upper"]  = bb.bollinger_hband()
    df["bb_middle"] = bb.bollinger_mavg()
    df["bb_lower"]  = bb.bollinger_lband()
    df["bb_pband"]  = bb.bollinger_pband()   # % within band

    # ── Volume indicators ─────────────────────────────────────────────────────
    df["obv"]         = ta.volume.OnBalanceVolumeIndicator(close, vol).on_balance_volume()
    df["vwap"]        = ta.volume.VolumeWeightedAveragePrice(high, low, close, vol).volume_weighted_average_price()

    # ── Returns & Volatility ──────────────────────────────────────────────────
    df["log_return"]   = np.log(close / close.shift(1))
    df["rolling_vol"]  = df["log_return"].rolling(config.VOL_WINDOW).std()
    df["momentum"]     = close - close.shift(config.VOL_WINDOW)

    # ── Price ratios ──────────────────────────────────────────────────────────
    df["price_sma_ratio"] = close / df["sma_long"]
    df["hl_spread"]       = (high - low) / close

    df.dropna(inplace=True)
    return df


def get_feature_columns(df: pd.DataFrame):
    """Return list of feature columns (excluding raw OHLCV)."""
    return [c for c in df.columns if c not in ["open","high","low","close","volume"]]


def build_state(df: pd.DataFrame, idx: int, window: int = None) -> np.ndarray:
    """Build flat state vector from window of features."""
    window = window or config.WINDOW_SIZE
    feature_cols = get_feature_columns(df)
    start = max(0, idx - window + 1)
    window_data = df[feature_cols].iloc[start:idx+1].values
    # Pad if needed
    if len(window_data) < window:
        pad = np.zeros((window - len(window_data), window_data.shape[1]))
        window_data = np.vstack([pad, window_data])
    return window_data.flatten().astype(np.float32)
