"""Module 2: Data Preprocessing - Cleaning, normalization, train/test split."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle missing values, sort by date."""
    df = df.copy()
    df = df[~df.index.duplicated(keep='first')]
    df.sort_index(inplace=True)
    df.ffill(inplace=True)
    df.dropna(inplace=True)
    return df


def split_data(df: pd.DataFrame, train_start, train_end, test_start, test_end):
    """Split dataframe into train and test sets."""
    train = df.loc[train_start:train_end].copy()
    test  = df.loc[test_start:test_end].copy()
    print(f"  [Preprocessing] Train: {len(train)} rows | Test: {len(test)} rows")
    return train, test


def normalize_features(df: pd.DataFrame, scaler=None):
    """MinMax normalize all feature columns (excludes OHLCV raw)."""
    # We only scale engineered features, not raw OHLCV
    feature_cols = [c for c in df.columns if c not in ["open","high","low","close","volume"]]
    if not feature_cols:
        return df, scaler
    if scaler is None:
        scaler = MinMaxScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler


def preprocess_pipeline(df: pd.DataFrame, train_start, train_end, test_start, test_end):
    """Full preprocessing pipeline."""
    df = clean_data(df)
    train, test = split_data(df, train_start, train_end, test_start, test_end)
    return train, test
