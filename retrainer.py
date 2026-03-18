"""
Self-Learning / Retraining Module
==================================
Implements automatic retraining of the RL model:
- Experience Replay: stores (state, action, reward, next_state) tuples
- Periodic retraining on newest data every N days
- Only replaces the saved model if the new version outperforms the old one
"""

import os
import json
import time
import yaml
import numpy as np
import pandas as pd
from collections import deque
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from data_pipeline import run_pipeline
from trading_env import TradingEnv


class ExperienceBuffer:
    """
    Experience Replay Buffer that stores (state, action, reward, next_state) tuples.
    Uses a deque with a max size to prevent memory overflow.
    """

    def __init__(self, max_size: int = 100000):
        """Initialize the buffer with a maximum size."""
        self.buffer = deque(maxlen=max_size)
        self.save_path = "data/experience_buffer.json"

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray):
        """Add an experience tuple to the buffer."""
        self.buffer.append({
            "state": state.tolist() if isinstance(state, np.ndarray) else state,
            "action": int(action),
            "reward": float(reward),
            "next_state": next_state.tolist() if isinstance(next_state, np.ndarray) else next_state,
            "timestamp": datetime.now().isoformat(),
        })

    def save(self):
        """Save the buffer to disk as JSON."""
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        # Save only metadata (full states are too large for JSON)
        meta = [{
            "action": e["action"],
            "reward": e["reward"],
            "timestamp": e["timestamp"],
        } for e in self.buffer]
        with open(self.save_path, "w") as f:
            json.dump(meta, f)
        print(f"[RETRAIN] Saved {len(self.buffer)} experiences to {self.save_path}")

    def load(self):
        """Load buffer metadata from disk."""
        if os.path.exists(self.save_path):
            with open(self.save_path, "r") as f:
                meta = json.load(f)
            print(f"[RETRAIN] Loaded {len(meta)} experience records")
            return meta
        return []

    def __len__(self):
        return len(self.buffer)


def evaluate_model(model: PPO, env: TradingEnv, n_steps: int = 100) -> float:
    """
    Evaluate a model on a given environment for n_steps.

    Args:
        model: Trained PPO model
        env: Trading environment
        n_steps: Number of steps to evaluate

    Returns:
        Mean reward over the evaluation
    """
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0

    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    return total_reward / max(steps, 1)


def retrain_model(config_path: str = "config.yaml") -> bool:
    """
    Retrain the RL model on the latest data.

    Process:
    1. Download and process the latest data
    2. Load the previous best model as starting point
    3. Train on the new data
    4. Evaluate both old and new models on a validation window
    5. Only save the new model if it outperforms the old one

    Args:
        config_path: Path to YAML config

    Returns:
        True if the model was updated, False otherwise
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    train_config = config["training"]
    env_config = config["environment"]
    risk_config = config["risk"]
    retrain_config = config["retraining"]

    # Step 1: Download fresh data
    print("[RETRAIN] Downloading latest data...")
    df = run_pipeline(config_path)

    # Use the most recent portion for training
    split_idx = int(len(df) * 0.7)  # 70% train, 30% for validation
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    val_df = df.iloc[split_idx:].reset_index(drop=True)

    print(f"[RETRAIN] Train: {len(train_df)} candles, Validation: {len(val_df)} candles")

    # Step 2: Create environments
    train_env = Monitor(TradingEnv(
        df=train_df,
        window_size=train_config["window_size"],
        initial_balance=env_config["initial_balance"],
        commission=env_config["commission"],
        max_position_pct=risk_config["max_position_pct"],
        stop_loss_pct=risk_config["stop_loss_pct"],
        max_daily_trades=risk_config["max_daily_trades"],
    ))

    val_env = TradingEnv(
        df=val_df,
        window_size=train_config["window_size"],
        initial_balance=env_config["initial_balance"],
        commission=env_config["commission"],
        max_position_pct=risk_config["max_position_pct"],
        stop_loss_pct=risk_config["stop_loss_pct"],
        max_daily_trades=risk_config["max_daily_trades"],
    )

    # Step 3: Load previous best model (if it exists)
    model_path = train_config["model_save_path"]
    old_model_reward = -np.inf

    if os.path.exists(model_path):
        print(f"[RETRAIN] Loading previous model from {model_path}...")
        old_model = PPO.load(model_path)
        old_model_reward = evaluate_model(old_model, val_env, retrain_config["validation_window"])
        print(f"[RETRAIN] Old model validation reward: {old_model_reward:.4f}")

        # Continue training from the existing model
        model = PPO.load(model_path, env=train_env)
    else:
        print("[RETRAIN] No previous model found. Training from scratch...")
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=0,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
        )

    # Step 4: Train on new data
    retrain_steps = min(train_config["total_timesteps"] // 5, 100000)  # Shorter retrain
    print(f"[RETRAIN] Retraining for {retrain_steps} timesteps...")
    model.learn(total_timesteps=retrain_steps, progress_bar=True)

    # Step 5: Evaluate new model
    new_model_reward = evaluate_model(model, val_env, retrain_config["validation_window"])
    print(f"[RETRAIN] New model validation reward: {new_model_reward:.4f}")

    # Step 6: Only replace if better
    if new_model_reward > old_model_reward:
        model.save(model_path)
        print(f"[RETRAIN] New model is better! Saved to {model_path}")
        print(f"[RETRAIN] Improvement: {old_model_reward:.4f} -> {new_model_reward:.4f}")
        return True
    else:
        print(f"[RETRAIN] New model ({new_model_reward:.4f}) did not beat old ({old_model_reward:.4f}). Keeping old model.")
        return False


def check_retrain_schedule(config_path: str = "config.yaml") -> bool:
    """
    Check if it's time to retrain based on the schedule.

    Returns:
        True if retraining is due
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    retrain_interval = config["retraining"]["retrain_interval_days"]
    timestamp_file = "data/last_retrain.txt"

    if os.path.exists(timestamp_file):
        with open(timestamp_file, "r") as f:
            last_retrain = datetime.fromisoformat(f.read().strip())
        days_since = (datetime.now() - last_retrain).days
        if days_since < retrain_interval:
            print(f"[RETRAIN] Last retrained {days_since} days ago. Next in {retrain_interval - days_since} days.")
            return False

    return True


def mark_retrain_complete():
    """Record the current timestamp as the last retrain time."""
    os.makedirs("data", exist_ok=True)
    with open("data/last_retrain.txt", "w") as f:
        f.write(datetime.now().isoformat())


if __name__ == "__main__":
    if check_retrain_schedule():
        updated = retrain_model()
        if updated:
            mark_retrain_complete()
    else:
        print("[RETRAIN] Retraining not due yet.")
