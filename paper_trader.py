"""
Alpaca Paper Trading Module
============================
Connects to Alpaca's paper trading API to execute trades based on
the trained RL model's decisions. Runs on a schedule (every hour),
fetches latest data, computes indicators, and executes actions.
"""

import os
import time
import json
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

import yfinance as yf
import ta as ta_lib
from stable_baselines3 import PPO

from trading_env import TradingEnv
from retrainer import ExperienceBuffer, check_retrain_schedule, retrain_model, mark_retrain_complete

# Load environment variables
load_dotenv()


def get_alpaca_client():
    """
    Initialize and return an Alpaca REST API client for paper trading.

    Returns:
        Alpaca REST client
    """
    try:
        import alpaca_trade_api as tradeapi
    except ImportError:
        raise ImportError("Install alpaca-trade-api: pip install alpaca-trade-api")

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "Alpaca API keys not configured. "
            "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your .env file. "
            "Get free keys at https://alpaca.markets"
        )

    api = tradeapi.REST(api_key, secret_key, base_url, api_version="v2")
    return api


def fetch_latest_data(ticker: str, window_size: int = 50) -> pd.DataFrame:
    """
    Fetch the latest candles needed for the model to make a prediction.
    Downloads enough data to compute technical indicators + fill the observation window.

    Args:
        ticker: Ticker symbol
        window_size: Number of candles the model needs

    Returns:
        DataFrame with OHLCV + technical indicators
    """
    # Download extra data for indicator warmup
    df = yf.download(ticker, period="30d", interval="1h", progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [col.strip().title() for col in df.columns]
    df = df.dropna()

    # Add technical indicators
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    df["RSI"] = ta_lib.momentum.RSIIndicator(close=close, window=14).rsi()

    macd = ta_lib.trend.MACD(close=close)
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()

    bb = ta_lib.volatility.BollingerBands(close=close, window=20, window_dev=2)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Middle"] = bb.bollinger_mavg()
    df["BB_Lower"] = bb.bollinger_lband()

    df["EMA_20"] = ta_lib.trend.EMAIndicator(close=close, window=20).ema_indicator()
    df["EMA_50"] = ta_lib.trend.EMAIndicator(close=close, window=50).ema_indicator()

    df["Volume_Change"] = volume.pct_change()

    # Normalized features
    df["BB_Upper_Norm"] = (df["BB_Upper"] - close) / close
    df["BB_Lower_Norm"] = (df["BB_Lower"] - close) / close
    df["EMA_20_Norm"] = (df["EMA_20"] - close) / close
    df["EMA_50_Norm"] = (df["EMA_50"] - close) / close

    df = df.dropna()

    return df


def execute_trade(api, action: int, ticker: str, config: dict):
    """
    Execute a trade on Alpaca based on the model's action.

    Args:
        api: Alpaca REST client
        action: 0=Hold, 1=Buy, 2=Sell
        ticker: Ticker symbol (converted for Alpaca format)
        config: Configuration dict
    """
    # Convert crypto ticker format for Alpaca (BTC-USD -> BTCUSD)
    alpaca_ticker = ticker.replace("-", "")

    try:
        account = api.get_account()
        portfolio_value = float(account.portfolio_value)
        buying_power = float(account.buying_power)

        # Check current position
        positions = api.list_positions()
        current_position = None
        for pos in positions:
            if pos.symbol == alpaca_ticker:
                current_position = pos
                break

        action_name = ["HOLD", "BUY", "SELL"][action]

        if action == 1 and current_position is None:
            # BUY: use max_position_pct of portfolio
            max_invest = portfolio_value * config["risk"]["max_position_pct"]
            invest_amount = min(max_invest, buying_power * 0.95)  # Leave some margin

            if invest_amount > 1.0:  # Minimum $1 order
                try:
                    api.submit_order(
                        symbol=alpaca_ticker,
                        notional=round(invest_amount, 2),
                        side="buy",
                        type="market",
                        time_in_force="gtc",
                    )
                    print(f"[TRADE] BUY ${invest_amount:.2f} of {alpaca_ticker}")
                except Exception as e:
                    print(f"[TRADE] BUY order failed: {e}")

        elif action == 2 and current_position is not None:
            # SELL: close the entire position
            try:
                api.close_position(alpaca_ticker)
                print(f"[TRADE] SELL all {alpaca_ticker} (was {current_position.qty} units)")
            except Exception as e:
                print(f"[TRADE] SELL order failed: {e}")

        else:
            print(f"[TRADE] {action_name} (no action needed)")

    except Exception as e:
        print(f"[TRADE] Error executing trade: {e}")


def log_trade(action: int, price: float, portfolio_value: float, ticker: str):
    """
    Log a trade decision to a file with timestamp, action, price, and portfolio value.
    """
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "trade_log.csv")

    action_name = ["HOLD", "BUY", "SELL"][action]
    timestamp = datetime.now().isoformat()

    # Create header if file doesn't exist
    if not os.path.exists(log_file):
        with open(log_file, "w") as f:
            f.write("timestamp,ticker,action,price,portfolio_value\n")

    with open(log_file, "a") as f:
        f.write(f"{timestamp},{ticker},{action_name},{price:.2f},{portfolio_value:.2f}\n")

    print(f"[LOG] {timestamp} | {ticker} | {action_name} | Price: ${price:.2f} | Portfolio: ${portfolio_value:.2f}")


def run_paper_trading(config_path: str = "config.yaml"):
    """
    Main paper trading loop:
    1. Load the trained model
    2. Every hour: fetch latest data, compute indicators, get model prediction
    3. Execute the trade via Alpaca API
    4. Log every decision
    5. Check if retraining is due

    Args:
        config_path: Path to YAML config
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    train_config = config["training"]
    ticker = config["data"]["ticker"]
    interval = config["paper_trading"]["trade_interval_seconds"]

    # Load the trained model
    model_path = train_config["model_save_path"]
    if not os.path.exists(model_path):
        model_path = model_path.replace(".zip", "_final.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError("No trained model found. Run training first.")

    print(f"[PAPER] Loading model from {model_path}...")
    model = PPO.load(model_path)

    # Initialize Alpaca client
    print("[PAPER] Connecting to Alpaca paper trading...")
    try:
        api = get_alpaca_client()
        account = api.get_account()
        print(f"[PAPER] Connected! Portfolio value: ${float(account.portfolio_value):,.2f}")
    except Exception as e:
        print(f"[PAPER] Warning: Could not connect to Alpaca: {e}")
        print("[PAPER] Running in simulation mode (no real orders)")
        api = None

    # Experience buffer for retraining
    exp_buffer = ExperienceBuffer(config["retraining"]["memory_buffer_size"])

    print(f"\n[PAPER] Starting paper trading loop for {ticker}")
    print(f"[PAPER] Checking every {interval} seconds")
    print("[PAPER] Press Ctrl+C to stop\n")

    trade_count = 0

    while True:
        try:
            # Fetch latest data
            print(f"\n{'='*40}")
            print(f"[PAPER] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            df = fetch_latest_data(ticker, train_config["window_size"])

            if len(df) < train_config["window_size"] + 1:
                print("[PAPER] Not enough data yet. Waiting...")
                time.sleep(interval)
                continue

            # Create a temporary environment for prediction
            env = TradingEnv(
                df=df.tail(train_config["window_size"] + 5).reset_index(drop=True),
                window_size=train_config["window_size"],
                initial_balance=config["environment"]["initial_balance"],
                commission=config["environment"]["commission"],
                max_position_pct=config["risk"]["max_position_pct"],
                stop_loss_pct=config["risk"]["stop_loss_pct"],
                max_daily_trades=config["risk"]["max_daily_trades"],
            )

            obs, _ = env.reset()

            # Get model prediction
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)

            current_price = float(df["Close"].iloc[-1])

            # Execute trade on Alpaca
            if api is not None:
                execute_trade(api, action, ticker, config)
                try:
                    account = api.get_account()
                    portfolio_value = float(account.portfolio_value)
                except Exception:
                    portfolio_value = 0.0
            else:
                portfolio_value = config["environment"]["initial_balance"]
                action_name = ["HOLD", "BUY", "SELL"][action]
                print(f"[PAPER] (Simulation) Action: {action_name} at ${current_price:.2f}")

            # Log the trade
            log_trade(action, current_price, portfolio_value, ticker)

            # Store experience
            next_obs, reward, _, _, _ = env.step(action)
            exp_buffer.add(obs, action, reward, next_obs)
            trade_count += 1

            # Periodically save experience buffer
            if trade_count % 24 == 0:  # Save every ~24 hours
                exp_buffer.save()

            # Check if retraining is due
            if check_retrain_schedule(config_path):
                print("\n[PAPER] Retraining scheduled! Starting...")
                updated = retrain_model(config_path)
                if updated:
                    mark_retrain_complete()
                    # Reload the improved model
                    model = PPO.load(train_config["model_save_path"])
                    print("[PAPER] Loaded updated model!")

            print(f"[PAPER] Next check in {interval} seconds...")
            time.sleep(interval)

        except KeyboardInterrupt:
            print("\n[PAPER] Trading stopped by user.")
            exp_buffer.save()
            break
        except Exception as e:
            print(f"[PAPER] Error: {e}")
            print(f"[PAPER] Retrying in {interval} seconds...")
            time.sleep(interval)


if __name__ == "__main__":
    run_paper_trading()
