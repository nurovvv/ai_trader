"""
RL Agent Training Module
========================
Trains a PPO (Proximal Policy Optimization) agent using Stable-Baselines3
on the custom trading environment. Saves the best model and logs training metrics.
"""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from trading_env import TradingEnv


class SaveBestModelCallback(BaseCallback):
    """
    Custom callback that saves the model whenever it achieves a new best mean reward.
    Also logs training metrics for later plotting.
    """

    def __init__(self, save_path: str, check_freq: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self.save_path = save_path
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        self.reward_history = []
        self.portfolio_history = []

    def _on_step(self) -> bool:
        """Called at every environment step during training."""
        if self.n_calls % self.check_freq == 0:
            # Get info from the environment
            infos = self.locals.get("infos", [])
            if infos:
                portfolio_val = infos[0].get("portfolio_value", 0)
                self.portfolio_history.append(portfolio_val)

            # Check recent rewards
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep["r"] for ep in self.model.ep_info_buffer])
                self.reward_history.append(mean_reward)

                if self.verbose:
                    print(f"[TRAIN] Step {self.n_calls} | Mean Reward: {mean_reward:.4f}")

                # Save if this is the best so far
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    self.model.save(self.save_path)
                    if self.verbose:
                        print(f"[TRAIN] New best model saved! Reward: {mean_reward:.4f}")

        return True


def train_agent(config_path: str = "config.yaml") -> str:
    """
    Train the PPO agent on historical data.

    Steps:
    1. Load processed data
    2. Split into training set (80%)
    3. Create the trading environment
    4. Train PPO with best-model callback
    5. Save training metrics and reward curve plot

    Args:
        config_path: Path to the YAML config file

    Returns:
        Path to the saved best model
    """
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    data_config = config["data"]
    train_config = config["training"]
    env_config = config["environment"]
    risk_config = config["risk"]

    # Load processed data
    data_path = data_config["data_file"]
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data file not found: {data_path}. Run data_pipeline.py first."
        )

    print("[TRAIN] Loading processed data...")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)

    # Split into train (80%) and test (20%)
    split_idx = int(len(df) * train_config["train_split"])
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    print(f"[TRAIN] Training on {len(train_df)} candles (80% of {len(df)})")

    # Create training environment
    env = TradingEnv(
        df=train_df,
        window_size=train_config["window_size"],
        initial_balance=env_config["initial_balance"],
        commission=env_config["commission"],
        max_position_pct=risk_config["max_position_pct"],
        stop_loss_pct=risk_config["stop_loss_pct"],
        max_daily_trades=risk_config["max_daily_trades"],
    )
    env = Monitor(env)

    # Set up logging directory
    log_dir = train_config["log_dir"]
    os.makedirs(log_dir, exist_ok=True)

    # Set up model save path
    model_save_path = train_config["model_save_path"]
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    # Create callback
    callback = SaveBestModelCallback(
        save_path=model_save_path,
        check_freq=5000,
        verbose=1,
    )

    # Check if tensorboard is available
    try:
        import tensorboard
        tb_log = log_dir
    except ImportError:
        tb_log = None  # Skip tensorboard logging if not installed

    # Create and train PPO agent
    print("[TRAIN] Initializing PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log=tb_log,
    )

    print(f"[TRAIN] Training for {train_config['total_timesteps']} timesteps...")
    model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=callback,
        progress_bar=True,
    )

    # Save final model (in case it's better than the callback's best)
    final_path = model_save_path.replace(".zip", "_final.zip")
    model.save(final_path)
    print(f"[TRAIN] Final model saved to {final_path}")

    # Plot training reward curve
    if callback.reward_history:
        plt.figure(figsize=(12, 6))
        plt.plot(callback.reward_history, linewidth=1.5)
        plt.title("Training Reward Over Time", fontsize=14)
        plt.xlabel("Checkpoint (every 5000 steps)")
        plt.ylabel("Mean Episode Reward")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = os.path.join(log_dir, "training_reward_curve.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[TRAIN] Reward curve saved to {plot_path}")

    # Save reward history to CSV
    reward_df = pd.DataFrame({
        "checkpoint": range(len(callback.reward_history)),
        "mean_reward": callback.reward_history,
    })
    reward_csv_path = os.path.join(log_dir, "reward_history.csv")
    reward_df.to_csv(reward_csv_path, index=False)
    print(f"[TRAIN] Reward history saved to {reward_csv_path}")

    print("[TRAIN] Training complete!")
    return model_save_path


if __name__ == "__main__":
    train_agent()
