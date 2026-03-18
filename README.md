# AI Self-Learning Trading Bot

A reinforcement learning trading bot that uses **PPO (Proximal Policy Optimization)** to trade stocks or crypto automatically. It learns from its own mistakes over time by rewarding profitable trades and penalizing losses.

> **⚠️ PAPER TRADING ONLY** — This bot is configured for paper trading. Never connect to real money accounts.

## Features

- **Reinforcement Learning** — PPO agent trained with Stable-Baselines3
- **Technical Indicators** — RSI, MACD, Bollinger Bands, EMA 20/50, Volume Change
- **Self-Learning** — Automatic retraining every 7 days on fresh data
- **Experience Replay** — Stores (state, action, reward, next_state) for continuous learning
- **Backtesting** — Full backtest with Sharpe ratio, max drawdown, win rate, and comparison to buy-and-hold
- **Risk Management** — Position sizing (20% max), stop-loss (10%), daily trade limit (5/day)
- **Alpaca Paper Trading** — Executes trades via Alpaca's free paper trading API
- **Live Dashboard** — Real-time portfolio tracking with matplotlib

## Project Structure

```
ai_trader/
├── main.py              # Main entry point (3 modes: train, backtest, trade)
├── config.yaml          # All configurable settings
├── requirements.txt     # Python dependencies
├── .env                 # API keys (never commit this!)
├── .env.example         # Template for API keys
├── .gitignore
├── data_pipeline.py     # Downloads and processes market data
├── trading_env.py       # Custom Gymnasium RL environment
├── train.py             # PPO training with best-model callback
├── backtest.py          # Model evaluation on unseen data
├── retrainer.py         # Self-learning / automatic retraining
├── paper_trader.py      # Alpaca paper trading integration
├── dashboard.py         # Live trading dashboard
├── data/                # Processed market data (CSV)
├── models/              # Saved RL models
├── logs/                # Training logs and trade logs
└── backtest/            # Backtest results and charts
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai_trader.git
cd ai_trader
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys (for paper trading)

1. Create a free account at [https://alpaca.markets](https://alpaca.markets)
2. Get your **paper trading** API keys
3. Copy `.env.example` to `.env` and add your keys:

```bash
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### Train the model

Downloads 2 years of BTC-USD hourly data, adds technical indicators, and trains the PPO agent:

```bash
python main.py --mode train
```

This will:
- Download and process market data → saved to `data/market_data.csv`
- Train the PPO agent for 500,000 timesteps
- Save the best model to `models/best_model.zip`
- Generate a training reward curve in `logs/`

### Backtest the model

Test on the 20% holdout data the model has never seen:

```bash
python main.py --mode backtest
```

Outputs:
- Total return %, Sharpe ratio, max drawdown, win rate
- Portfolio vs. buy-and-hold comparison chart → `backtest/backtest_results.png`
- Results CSV → `backtest/results.csv`

### Start paper trading

Connects to Alpaca and trades every hour:

```bash
python main.py --mode trade
```

This will:
- Load the trained model
- Every hour: fetch latest data → compute indicators → get prediction → execute trade
- Log every decision to `logs/trade_log.csv`
- Automatically retrain every 7 days

### Force retraining

```bash
python main.py --mode retrain
```

### Launch dashboard

```bash
python main.py --mode dashboard
```

## Configuration

Edit `config.yaml` to customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `data.ticker` | `BTC-USD` | Asset to trade |
| `data.period` | `2y` | Historical data period |
| `data.interval` | `1h` | Candle interval |
| `training.total_timesteps` | `500000` | Training steps |
| `training.window_size` | `20` | Lookback window |
| `environment.initial_balance` | `10000` | Starting balance |
| `risk.max_position_pct` | `0.20` | Max 20% per trade |
| `risk.stop_loss_pct` | `0.10` | 10% drawdown stop-loss |
| `risk.max_daily_trades` | `5` | Max trades per day |
| `retraining.retrain_interval_days` | `7` | Retrain every 7 days |

## Risk Management

The following safety rules **override** the model's decisions:

1. **Position Sizing** — Never invest more than 20% of portfolio in a single trade
2. **Stop-Loss** — If portfolio drops 10% from peak, trading is paused automatically
3. **Daily Limit** — Maximum 5 trades per day to prevent overtrading
4. **Paper Only** — Configured for Alpaca paper trading endpoint only

## Tech Stack

- **Python 3.10+**
- **Stable-Baselines3** — PPO reinforcement learning
- **Gymnasium** — Custom trading environment
- **yfinance** — Market data
- **ta** — Technical analysis indicators
- **Alpaca Trade API** — Paper trading execution
- **matplotlib / plotly** — Visualization

## License

MIT
