"""
Data Pipeline Module
====================
Downloads historical OHLCV data using yfinance, cleans it,
adds technical indicators (RSI, MACD, Bollinger Bands, EMA 20/50, Volume change),
and saves the processed data as a CSV.
"""

import os
import yaml
import pandas as pd
import numpy as np
import yfinance as yf
import ta


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """
    Download historical OHLCV data from Yahoo Finance.

    Args:
        ticker: Stock/crypto ticker symbol (e.g., 'BTC-USD')
        period: How far back to fetch (e.g., '2y')
        interval: Candle interval (e.g., '1h')

    Returns:
        DataFrame with OHLCV columns
    """
    print(f"[DATA] Downloading {ticker} data (period={period}, interval={interval})...")
    df = yf.download(ticker, period=period, interval=interval, progress=False)

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"[DATA] Downloaded {len(df)} rows")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw OHLCV data:
    - Remove rows with null values
    - Ensure proper column names
    - Sort by date
    """
    print("[DATA] Cleaning data...")

    # Ensure standard column names
    df.columns = [col.strip().title() for col in df.columns]

    # Drop any rows with NaN values
    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"[DATA] Dropped {dropped} rows with null values")

    # Sort by index (date)
    df = df.sort_index()

    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to the dataframe:
    - RSI (Relative Strength Index)
    - MACD (Moving Average Convergence Divergence)
    - Bollinger Bands (upper, middle, lower)
    - EMA 20 (Exponential Moving Average, 20-period)
    - EMA 50 (Exponential Moving Average, 50-period)
    - Volume Change (percent change in volume)
    """
    print("[DATA] Adding technical indicators...")

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # RSI - measures overbought/oversold conditions
    df["RSI"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    # MACD - trend-following momentum indicator
    macd = ta.trend.MACD(close=close)
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()

    # Bollinger Bands - volatility indicator
    bb = ta.volatility.BollingerBands(close=close, window=20, window_dev=2)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Middle"] = bb.bollinger_mavg()
    df["BB_Lower"] = bb.bollinger_lband()

    # EMA 20 and EMA 50 - exponential moving averages
    df["EMA_20"] = ta.trend.EMAIndicator(close=close, window=20).ema_indicator()
    df["EMA_50"] = ta.trend.EMAIndicator(close=close, window=50).ema_indicator()

    # Volume change (percentage)
    df["Volume_Change"] = volume.pct_change()

    # Normalize price-based indicators relative to close price
    df["BB_Upper_Norm"] = (df["BB_Upper"] - close) / close
    df["BB_Lower_Norm"] = (df["BB_Lower"] - close) / close
    df["EMA_20_Norm"] = (df["EMA_20"] - close) / close
    df["EMA_50_Norm"] = (df["EMA_50"] - close) / close

    # Drop rows with NaN from indicator computation
    df = df.dropna()

    print(f"[DATA] Final dataset: {len(df)} rows, {len(df.columns)} columns")
    return df


def run_pipeline(config_path: str = "config.yaml") -> pd.DataFrame:
    """
    Execute the full data pipeline:
    1. Download data
    2. Clean data
    3. Add technical indicators
    4. Save to CSV

    Returns:
        Processed DataFrame
    """
    config = load_config(config_path)
    data_config = config["data"]

    # Download
    df = download_data(
        ticker=data_config["ticker"],
        period=data_config["period"],
        interval=data_config["interval"],
    )

    # Clean
    df = clean_data(df)

    # Add indicators
    df = add_technical_indicators(df)

    # Save to CSV
    save_path = data_config["data_file"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path)
    print(f"[DATA] Saved processed data to {save_path}")

    return df


if __name__ == "__main__":
    df = run_pipeline()
    print(df.tail())
