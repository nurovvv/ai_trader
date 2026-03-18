"""
Trading Dashboard Module
=========================
Displays live trading information using matplotlib:
- Current portfolio value
- Open positions
- Recent trades
- Cumulative profit/loss
- Win rate

Refreshes every 60 seconds (configurable).
"""

import os
import yaml
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # Interactive backend for live display
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime


def load_trade_log() -> pd.DataFrame:
    """Load the trade log CSV file."""
    log_file = "logs/trade_log.csv"
    if os.path.exists(log_file):
        df = pd.read_csv(log_file, parse_dates=["timestamp"])
        return df
    return pd.DataFrame(columns=["timestamp", "ticker", "action", "price", "portfolio_value"])


def calculate_stats(trade_df: pd.DataFrame) -> dict:
    """
    Calculate trading statistics from the trade log.

    Returns:
        Dictionary of stats: portfolio value, P&L, win rate, trade counts
    """
    if trade_df.empty:
        return {
            "portfolio_value": 0.0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "total_trades": 0,
            "buy_count": 0,
            "sell_count": 0,
            "hold_count": 0,
            "win_rate": 0.0,
        }

    latest_portfolio = trade_df["portfolio_value"].iloc[-1]
    initial_portfolio = trade_df["portfolio_value"].iloc[0]
    total_pnl = latest_portfolio - initial_portfolio
    total_pnl_pct = (total_pnl / initial_portfolio * 100) if initial_portfolio > 0 else 0

    # Count actions
    buy_count = len(trade_df[trade_df["action"] == "BUY"])
    sell_count = len(trade_df[trade_df["action"] == "SELL"])
    hold_count = len(trade_df[trade_df["action"] == "HOLD"])

    # Calculate win rate from buy-sell pairs
    wins = 0
    total_closed = 0
    buy_price = None
    for _, row in trade_df.iterrows():
        if row["action"] == "BUY":
            buy_price = row["price"]
        elif row["action"] == "SELL" and buy_price is not None:
            if row["price"] > buy_price:
                wins += 1
            total_closed += 1
            buy_price = None

    win_rate = wins / max(total_closed, 1)

    return {
        "portfolio_value": latest_portfolio,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "total_trades": buy_count + sell_count,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "hold_count": hold_count,
        "win_rate": win_rate,
    }


def run_dashboard(config_path: str = "config.yaml"):
    """
    Launch the live trading dashboard.
    Displays portfolio performance with auto-refresh.

    Args:
        config_path: Path to YAML config
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    refresh_interval = config["dashboard"]["refresh_interval_seconds"] * 1000  # ms

    # Set up the figure
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("AI Trading Bot — Live Dashboard", fontsize=18, fontweight="bold")

    # Create subplots
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)
    ax_portfolio = fig.add_subplot(gs[0, :])  # Portfolio value over time (full width)
    ax_actions = fig.add_subplot(gs[1, 0])     # Action distribution
    ax_stats = fig.add_subplot(gs[1, 1])       # Stats text
    ax_recent = fig.add_subplot(gs[2, :])      # Recent trades table

    def update(frame):
        """Update all dashboard panels."""
        trade_df = load_trade_log()
        stats = calculate_stats(trade_df)

        # Clear all axes
        for ax in [ax_portfolio, ax_actions, ax_stats, ax_recent]:
            ax.clear()

        if trade_df.empty:
            fig.suptitle("AI Trading Bot — Waiting for trades...", fontsize=18)
            return

        # --- Portfolio Value Over Time ---
        ax_portfolio.plot(
            trade_df["timestamp"], trade_df["portfolio_value"],
            color="#2196F3", linewidth=2, label="Portfolio Value"
        )
        ax_portfolio.fill_between(
            trade_df["timestamp"], trade_df["portfolio_value"],
            alpha=0.1, color="#2196F3"
        )
        ax_portfolio.set_title("Portfolio Value Over Time", fontsize=14)
        ax_portfolio.set_ylabel("Value ($)")
        ax_portfolio.grid(True, alpha=0.3)
        ax_portfolio.legend()

        # --- Action Distribution (Pie Chart) ---
        action_counts = [stats["buy_count"], stats["sell_count"], stats["hold_count"]]
        action_labels = ["Buy", "Sell", "Hold"]
        colors = ["#4CAF50", "#F44336", "#9E9E9E"]

        if sum(action_counts) > 0:
            ax_actions.pie(
                action_counts, labels=action_labels, colors=colors,
                autopct="%1.0f%%", startangle=90, textprops={"fontsize": 11}
            )
        ax_actions.set_title("Action Distribution", fontsize=14)

        # --- Stats Panel ---
        ax_stats.axis("off")
        pnl_color = "#4CAF50" if stats["total_pnl"] >= 0 else "#F44336"
        stats_text = (
            f"Portfolio Value:  ${stats['portfolio_value']:,.2f}\n\n"
            f"Total P&L:  ${stats['total_pnl']:,.2f} ({stats['total_pnl_pct']:.1f}%)\n\n"
            f"Total Trades:  {stats['total_trades']}\n\n"
            f"Win Rate:  {stats['win_rate']:.1%}\n\n"
            f"Last Updated:  {datetime.now().strftime('%H:%M:%S')}"
        )
        ax_stats.text(
            0.1, 0.9, stats_text, transform=ax_stats.transAxes,
            fontsize=13, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        )
        ax_stats.set_title("Key Metrics", fontsize=14)

        # --- Recent Trades Table ---
        ax_recent.axis("off")
        if len(trade_df) > 0:
            recent = trade_df.tail(10).copy()
            recent["timestamp"] = recent["timestamp"].dt.strftime("%m/%d %H:%M")
            recent["price"] = recent["price"].apply(lambda x: f"${x:,.2f}")
            recent["portfolio_value"] = recent["portfolio_value"].apply(lambda x: f"${x:,.2f}")

            table_data = recent[["timestamp", "ticker", "action", "price", "portfolio_value"]].values.tolist()
            col_labels = ["Time", "Ticker", "Action", "Price", "Portfolio"]

            table = ax_recent.table(
                cellText=table_data,
                colLabels=col_labels,
                cellLoc="center",
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)

            # Color the action cells
            for i, row in enumerate(table_data):
                action_cell = table[i + 1, 2]
                if row[2] == "BUY":
                    action_cell.set_facecolor("#C8E6C9")
                elif row[2] == "SELL":
                    action_cell.set_facecolor("#FFCDD2")

        ax_recent.set_title("Recent Trades (last 10)", fontsize=14)

        fig.suptitle(
            f"AI Trading Bot — Live Dashboard | "
            f"Portfolio: ${stats['portfolio_value']:,.2f} | "
            f"P&L: {stats['total_pnl_pct']:.1f}%",
            fontsize=16, fontweight="bold"
        )

    # Animate with refresh interval
    ani = FuncAnimation(fig, update, interval=refresh_interval, cache_frame_data=False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def generate_static_dashboard(config_path: str = "config.yaml", output_path: str = "logs/dashboard.png"):
    """
    Generate a static dashboard image (for headless environments).

    Args:
        config_path: Path to YAML config
        output_path: Where to save the image
    """
    matplotlib.use("Agg")  # Switch to non-interactive backend

    trade_df = load_trade_log()
    stats = calculate_stats(trade_df)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("AI Trading Bot — Dashboard Snapshot", fontsize=18, fontweight="bold")

    if trade_df.empty:
        plt.text(0.5, 0.5, "No trades recorded yet.", ha="center", va="center",
                 fontsize=20, transform=fig.transFigure)
    else:
        gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)

        # Portfolio value
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(trade_df["timestamp"], trade_df["portfolio_value"],
                 color="#2196F3", linewidth=2)
        ax1.fill_between(trade_df["timestamp"], trade_df["portfolio_value"],
                         alpha=0.1, color="#2196F3")
        ax1.set_title("Portfolio Value Over Time")
        ax1.set_ylabel("Value ($)")
        ax1.grid(True, alpha=0.3)

        # Stats
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.axis("off")
        stats_text = (
            f"Portfolio: ${stats['portfolio_value']:,.2f}\n"
            f"P&L: ${stats['total_pnl']:,.2f} ({stats['total_pnl_pct']:.1f}%)\n"
            f"Trades: {stats['total_trades']}\n"
            f"Win Rate: {stats['win_rate']:.1%}"
        )
        ax2.text(0.1, 0.8, stats_text, fontsize=14, verticalalignment="top",
                 fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax2.set_title("Key Metrics")

        # Action pie
        ax3 = fig.add_subplot(gs[1, 1])
        counts = [stats["buy_count"], stats["sell_count"], stats["hold_count"]]
        if sum(counts) > 0:
            ax3.pie(counts, labels=["Buy", "Sell", "Hold"],
                    colors=["#4CAF50", "#F44336", "#9E9E9E"],
                    autopct="%1.0f%%")
        ax3.set_title("Action Distribution")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[DASHBOARD] Saved snapshot to {output_path}")


if __name__ == "__main__":
    run_dashboard()
