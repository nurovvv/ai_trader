"""
Custom Gymnasium Trading Environment
=====================================
A reinforcement learning environment for trading that:
- Observes a window of recent candles with technical indicators
- Supports 3 actions: Hold (0), Buy (1), Sell (2)
- Rewards profitable trades, penalizes losses and large drawdowns
- Tracks portfolio value, number of trades, and win rate
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class TradingEnv(gym.Env):
    """
    Custom trading environment compatible with Gymnasium and Stable-Baselines3.

    Observation: sliding window of the last N candles with features
    Action: 0=Hold, 1=Buy, 2=Sell
    Reward: profit from trade, penalty for losses, extra penalty for drawdowns > 5%
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int = 20,
        initial_balance: float = 10000.0,
        commission: float = 0.001,
        max_position_pct: float = 0.20,
        stop_loss_pct: float = 0.10,
        max_daily_trades: int = 5,
        render_mode: str = None,
    ):
        """
        Initialize the trading environment.

        Args:
            df: DataFrame with OHLCV + technical indicator columns
            window_size: Number of past candles to include in observation
            initial_balance: Starting cash balance
            commission: Trading commission rate (e.g., 0.001 = 0.1%)
            max_position_pct: Max fraction of portfolio per trade (risk management)
            stop_loss_pct: Pause trading if drawdown exceeds this (risk management)
            max_daily_trades: Max trades allowed per day (risk management)
            render_mode: 'human' for printing status
        """
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.commission = commission
        self.render_mode = render_mode

        # Risk management parameters
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.max_daily_trades = max_daily_trades

        # Select feature columns (exclude raw OHLCV, use normalized indicators)
        self.feature_columns = [
            "RSI", "MACD", "MACD_Signal", "MACD_Hist",
            "BB_Upper_Norm", "BB_Lower_Norm",
            "EMA_20_Norm", "EMA_50_Norm",
            "Volume_Change",
        ]

        # Normalize Close price changes for the observation
        self.close_prices = self.df["Close"].values.astype(np.float32)
        self.features = self.df[self.feature_columns].values.astype(np.float32)

        # Replace any NaN/inf in features with 0
        self.features = np.nan_to_num(self.features, nan=0.0, posinf=0.0, neginf=0.0)

        self.n_features = len(self.feature_columns) + 3  # +3 for price_change, position, portfolio_norm

        # Action space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)

        # Observation space: window_size x n_features
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size, self.n_features),
            dtype=np.float32,
        )

        # State tracking
        self.reset()

    def reset(self, seed=None, options=None):
        """Reset the environment to the initial state."""
        super().reset(seed=seed)

        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.cost_basis = 0.0  # Average price paid per share
        self.total_trades = 0
        self.winning_trades = 0
        self.peak_portfolio = self.initial_balance
        self.daily_trades = 0
        self.last_trade_day = -1
        self.trading_paused = False

        # Experience tracking for replay buffer
        self.trade_log = []

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def _get_observation(self) -> np.ndarray:
        """
        Build the observation window: last N candles of features + portfolio state.
        Each row contains technical indicators + price change + position flag + normalized portfolio value.
        """
        start = self.current_step - self.window_size
        end = self.current_step

        # Technical indicator features
        window_features = self.features[start:end].copy()

        # Price change (percent) for each candle in the window
        price_changes = np.zeros((self.window_size, 1), dtype=np.float32)
        for i in range(self.window_size):
            idx = start + i
            if idx > 0:
                price_changes[i] = (self.close_prices[idx] - self.close_prices[idx - 1]) / self.close_prices[idx - 1]

        # Position flag: 1 if holding, 0 if not (broadcast to all rows)
        position = np.full((self.window_size, 1), float(self.shares_held > 0), dtype=np.float32)

        # Normalized portfolio value (relative to initial balance)
        portfolio_val = self._portfolio_value()
        portfolio_norm = np.full(
            (self.window_size, 1),
            portfolio_val / self.initial_balance,
            dtype=np.float32,
        )

        # Stack all features
        obs = np.concatenate([window_features, price_changes, position, portfolio_norm], axis=1)

        return obs

    def _portfolio_value(self) -> float:
        """Calculate the current total portfolio value (cash + holdings)."""
        current_price = self.close_prices[self.current_step]
        return self.balance + self.shares_held * current_price

    def _get_info(self) -> dict:
        """Return current environment info."""
        portfolio_val = self._portfolio_value()
        win_rate = self.winning_trades / max(self.total_trades, 1)
        return {
            "portfolio_value": portfolio_val,
            "balance": self.balance,
            "shares_held": self.shares_held,
            "total_trades": self.total_trades,
            "win_rate": win_rate,
            "total_return_pct": (portfolio_val - self.initial_balance) / self.initial_balance * 100,
        }

    def step(self, action: int):
        """
        Execute one step in the environment.

        Args:
            action: 0=Hold, 1=Buy, 2=Sell

        Returns:
            observation, reward, terminated, truncated, info
        """
        current_price = self.close_prices[self.current_step]
        prev_portfolio = self._portfolio_value()

        # --- Risk Management Overrides ---
        # Check daily trade limit
        current_day = self.current_step // 24  # Approximate day boundary for hourly data
        if current_day != self.last_trade_day:
            self.daily_trades = 0
            self.last_trade_day = current_day

        # Check stop-loss: if drawdown from peak > stop_loss_pct, pause trading
        if prev_portfolio > self.peak_portfolio:
            self.peak_portfolio = prev_portfolio

        drawdown = (self.peak_portfolio - prev_portfolio) / self.peak_portfolio
        if drawdown > self.stop_loss_pct:
            self.trading_paused = True

        # If trading is paused or daily limit reached, force HOLD
        if self.trading_paused or self.daily_trades >= self.max_daily_trades:
            action = 0  # Force hold

        # Resume trading if portfolio recovers above 95% of peak
        if self.trading_paused and drawdown < (self.stop_loss_pct * 0.5):
            self.trading_paused = False

        # --- Execute Action ---
        reward = 0.0

        if action == 1 and self.shares_held == 0:
            # BUY: invest max_position_pct of portfolio
            invest_amount = self.balance * self.max_position_pct
            commission_cost = invest_amount * self.commission
            shares_to_buy = (invest_amount - commission_cost) / current_price

            if shares_to_buy > 0 and invest_amount <= self.balance:
                self.shares_held = shares_to_buy
                self.balance -= invest_amount
                self.cost_basis = current_price
                self.total_trades += 1
                self.daily_trades += 1
                self.trade_log.append({
                    "step": self.current_step,
                    "action": "BUY",
                    "price": current_price,
                    "shares": shares_to_buy,
                    "portfolio": self._portfolio_value(),
                })

        elif action == 2 and self.shares_held > 0:
            # SELL: sell all shares
            sell_value = self.shares_held * current_price
            commission_cost = sell_value * self.commission
            net_proceeds = sell_value - commission_cost

            # Calculate trade profit
            trade_profit = net_proceeds - (self.shares_held * self.cost_basis)
            reward = trade_profit / self.initial_balance  # Normalize reward

            if trade_profit > 0:
                self.winning_trades += 1

            self.balance += net_proceeds
            self.shares_held = 0.0
            self.cost_basis = 0.0
            self.total_trades += 1
            self.daily_trades += 1
            self.trade_log.append({
                "step": self.current_step,
                "action": "SELL",
                "price": current_price,
                "shares": 0,
                "portfolio": self._portfolio_value(),
            })

        # --- Calculate Step Reward ---
        new_portfolio = self._portfolio_value()
        portfolio_change = (new_portfolio - prev_portfolio) / self.initial_balance

        # Base reward: portfolio change
        reward += portfolio_change

        # Extra penalty for large drawdowns (> 5%)
        current_drawdown = (self.peak_portfolio - new_portfolio) / self.peak_portfolio
        if current_drawdown > 0.05:
            reward -= current_drawdown * 0.5  # Penalty proportional to drawdown

        # Move to next step
        self.current_step += 1

        # Check if episode is done
        terminated = self.current_step >= len(self.df) - 1
        truncated = False

        observation = self._get_observation() if not terminated else np.zeros(
            (self.window_size, self.n_features), dtype=np.float32
        )
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def render(self):
        """Print current portfolio status."""
        if self.render_mode == "human":
            info = self._get_info()
            print(
                f"Step {self.current_step} | "
                f"Portfolio: ${info['portfolio_value']:.2f} | "
                f"Balance: ${info['balance']:.2f} | "
                f"Shares: {info['shares_held']:.4f} | "
                f"Trades: {info['total_trades']} | "
                f"Win Rate: {info['win_rate']:.1%} | "
                f"Return: {info['total_return_pct']:.2f}%"
            )

    def get_trade_log(self) -> list:
        """Return the list of all trades made during the episode."""
        return self.trade_log
