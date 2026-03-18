"""
Backtesting Module
==================
Tests the trained RL model on unseen data (the 20% hold-out set).
Computes performance metrics and plots portfolio value vs. buy-and-hold.
"""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from trading_env import TradingEnv


def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """
    Calculate the annualized Sharpe ratio.

    Args:
        returns: Array of periodic returns
        risk_free_rate: Risk-free rate (annualized)

    Returns:
        Sharpe ratio (annualized for hourly data)
    """
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    excess_returns = returns - risk_free_rate / (365 * 24)  # Hourly risk-free rate
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(365 * 24)


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """
    Calculate the maximum drawdown (as a percentage).

    Args:
        portfolio_values: Array of portfolio values over time

    Returns:
        Maximum drawdown as a decimal (e.g., 0.15 = 15%)
    """
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak - portfolio_values) / peak
    return np.max(drawdown)


def run_backtest(config_path: str = "config.yaml") -> dict:
    """
    Backtest the trained model on unseen test data.

    Steps:
    1. Load test data (20% holdout)
    2. Load the best trained model
    3. Run the model through the test environment
    4. Compute metrics: total return, Sharpe ratio, max drawdown, win rate, trade count
    5. Plot portfolio value vs. buy-and-hold
    6. Save results to CSV

    Args:
        config_path: Path to YAML config

    Returns:
        Dictionary of backtest results
    """
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    data_config = config["data"]
    train_config = config["training"]
    env_config = config["environment"]
    risk_config = config["risk"]

    # Load data and split
    print("[BACKTEST] Loading data...")
    df = pd.read_csv(data_config["data_file"], index_col=0, parse_dates=True)
    split_idx = int(len(df) * train_config["train_split"])
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    print(f"[BACKTEST] Testing on {len(test_df)} candles (unseen data)")

    # Create test environment
    env = TradingEnv(
        df=test_df,
        window_size=train_config["window_size"],
        initial_balance=env_config["initial_balance"],
        commission=env_config["commission"],
        max_position_pct=risk_config["max_position_pct"],
        stop_loss_pct=risk_config["stop_loss_pct"],
        max_daily_trades=risk_config["max_daily_trades"],
    )

    # Load the trained model
    model_path = train_config["model_save_path"]
    if not os.path.exists(model_path):
        # Try the final model
        model_path = model_path.replace(".zip", "_final.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found. Run training first."
        )

    print(f"[BACKTEST] Loading model from {model_path}...")
    model = PPO.load(model_path)

    # Run the model through the test data
    print("[BACKTEST] Running backtest...")
    obs, info = env.reset()
    portfolio_values = [env_config["initial_balance"]]
    actions_taken = []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        portfolio_values.append(info["portfolio_value"])
        actions_taken.append(int(action))
        done = terminated or truncated

    portfolio_values = np.array(portfolio_values)

    # Calculate buy-and-hold strategy for comparison
    initial_price = test_df["Close"].iloc[train_config["window_size"]]
    buy_hold_values = (
        test_df["Close"].iloc[train_config["window_size"]:].values
        / initial_price
        * env_config["initial_balance"]
    )

    # Align lengths
    min_len = min(len(portfolio_values), len(buy_hold_values))
    portfolio_values = portfolio_values[:min_len]
    buy_hold_values = buy_hold_values[:min_len]

    # Calculate metrics
    returns = np.diff(portfolio_values) / portfolio_values[:-1]
    total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] * 100
    sharpe = calculate_sharpe_ratio(returns)
    max_dd = calculate_max_drawdown(portfolio_values) * 100
    trade_info = info
    win_rate = trade_info.get("win_rate", 0)
    total_trades = trade_info.get("total_trades", 0)

    buy_hold_return = (buy_hold_values[-1] - buy_hold_values[0]) / buy_hold_values[0] * 100

    results = {
        "total_return_pct": round(total_return, 2),
        "buy_hold_return_pct": round(buy_hold_return, 2),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate": round(win_rate, 4),
        "total_trades": total_trades,
        "final_portfolio": round(portfolio_values[-1], 2),
    }

    # Print results
    print("\n" + "=" * 50)
    print("        BACKTEST RESULTS")
    print("=" * 50)
    print(f"  Total Return:       {results['total_return_pct']:.2f}%")
    print(f"  Buy & Hold Return:  {results['buy_hold_return_pct']:.2f}%")
    print(f"  Sharpe Ratio:       {results['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown:       {results['max_drawdown_pct']:.2f}%")
    print(f"  Win Rate:           {results['win_rate']:.1%}")
    print(f"  Total Trades:       {results['total_trades']}")
    print(f"  Final Portfolio:    ${results['final_portfolio']:,.2f}")
    print("=" * 50 + "\n")

    # Save results to CSV
    os.makedirs("backtest", exist_ok=True)
    results_df = pd.DataFrame([results])
    results_df.to_csv("backtest/results.csv", index=False)
    print("[BACKTEST] Results saved to backtest/results.csv")

    # Plot portfolio vs buy-and-hold
    plt.figure(figsize=(14, 7))
    plt.plot(portfolio_values, label=f"RL Agent ({total_return:.1f}%)", linewidth=2, color="#2196F3")
    plt.plot(buy_hold_values, label=f"Buy & Hold ({buy_hold_return:.1f}%)", linewidth=2, color="#FF9800", linestyle="--")
    plt.title("Backtest: RL Agent vs Buy & Hold", fontsize=16)
    plt.xlabel("Time Step (hours)")
    plt.ylabel("Portfolio Value ($)")
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = "backtest/backtest_results.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[BACKTEST] Chart saved to {plot_path}")

    return results


if __name__ == "__main__":
    run_backtest()
