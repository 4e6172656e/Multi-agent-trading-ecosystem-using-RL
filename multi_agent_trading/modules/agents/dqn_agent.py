"""
DQN Agent wrapper using Stable-Baselines3.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor


def create_dqn_agent(env, ticker: str):
    """Instantiate a DQN agent."""
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=config.LEARNING_RATE,
        batch_size=config.BATCH_SIZE,
        gamma=config.GAMMA,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        policy_kwargs=config.POLICY_KWARGS,
        verbose=0,
        tensorboard_log=config.LOGS_DIR,
    )
    return model


def train_dqn(env, ticker: str, timesteps: int = None):
    """Train a DQN agent and return the trained model."""
    timesteps = timesteps or config.DQN_TIMESTEPS
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    env = Monitor(env)
    model = create_dqn_agent(env, ticker)

    print(f"  [DQN] Training agent for {ticker} | timesteps={timesteps:,}")
    model.learn(total_timesteps=timesteps, progress_bar=True)

    save_path = os.path.join(config.MODELS_DIR, f"dqn_{ticker}")
    model.save(save_path)
    print(f"  [DQN] Saved → {save_path}.zip")
    return model


def load_dqn(ticker: str, env):
    """Load a saved DQN model."""
    path = os.path.join(config.MODELS_DIR, f"dqn_{ticker}.zip")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved DQN model for {ticker} at {path}")
    return DQN.load(path, env=env)
