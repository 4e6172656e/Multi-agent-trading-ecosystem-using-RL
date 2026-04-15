"""
PPO Agent - Stable-Baselines3
FIXED: Monitor wrapper on eval env + checkpoint callbacks to resume training
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList
)
from stable_baselines3.common.monitor import Monitor


def create_ppo_agent(env, ticker: str):
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=config.LEARNING_RATE,
        n_steps=config.N_STEPS,
        batch_size=config.BATCH_SIZE,
        gamma=config.GAMMA,
        policy_kwargs=config.POLICY_KWARGS,
        verbose=0,
        tensorboard_log=config.LOGS_DIR,
    )
    return model


def train_ppo(env_train, ticker: str, timesteps: int = None, eval_env=None):
    """
    Train PPO agent with:
    - CheckpointCallback: saves every 10k steps → models/checkpoints/ppo_{ticker}_*
    - EvalCallback: saves best model separately (eval env wrapped in Monitor)
    - Auto-resumes from latest checkpoint if one exists
    """
    timesteps = timesteps or config.PPO_TIMESTEPS
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    ckpt_dir = os.path.join(config.MODELS_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── Wrap train env in Monitor ─────────────────────────────────────────────
    env_train = Monitor(env_train)

    # ── Check for existing checkpoint to resume from ──────────────────────────
    model, steps_done = _load_checkpoint_if_exists(ticker, env_train, ckpt_dir)
    remaining = max(0, timesteps - steps_done)

    if remaining == 0:
        print(f"  [PPO] {ticker} already fully trained ({steps_done:,} steps). Skipping.")
        return model

    if steps_done > 0:
        print(f"  [PPO] Resuming {ticker} from checkpoint ({steps_done:,}/{timesteps:,} steps done)")
    else:
        print(f"  [PPO] Training {ticker} | {timesteps:,} steps")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = []

    # Checkpoint every 10k steps
    ckpt_cb = CheckpointCallback(
        save_freq=10_000,
        save_path=ckpt_dir,
        name_prefix=f"ppo_{ticker}",
        verbose=0,
    )
    callbacks.append(ckpt_cb)

    # Eval callback — MUST wrap eval_env in Monitor to suppress the warning
    if eval_env is not None:
        eval_env_wrapped = Monitor(eval_env)
        eval_cb = EvalCallback(
            eval_env_wrapped,
            best_model_save_path=os.path.join(config.MODELS_DIR, f"ppo_{ticker}_best"),
            log_path=config.LOGS_DIR,
            eval_freq=max(5_000, config.N_STEPS),  # never eval more often than a rollout
            n_eval_episodes=3,
            deterministic=True,
            verbose=0,
        )
        callbacks.append(eval_cb)

    model.learn(
        total_timesteps=remaining,
        callback=CallbackList(callbacks),
        reset_num_timesteps=False,   # keep step count when resuming
        progress_bar=True,
    )

    # ── Save final model ───────────────────────────────────────────────────────
    save_path = os.path.join(config.MODELS_DIR, f"ppo_{ticker}")
    model.save(save_path)
    print(f"  [PPO] Saved → {save_path}.zip")
    return model


def _load_checkpoint_if_exists(ticker: str, env, ckpt_dir: str):
    """
    Scans checkpoint dir for the latest checkpoint for this ticker.
    Returns (model, steps_already_done).
    """
    import glob
    pattern = os.path.join(ckpt_dir, f"ppo_{ticker}_*_steps.zip")
    checkpoints = glob.glob(pattern)

    if not checkpoints:
        # No checkpoint — fresh model
        return create_ppo_agent(env, ticker), 0

    # Pick the one with the highest step count
    def extract_steps(path):
        try:
            return int(os.path.basename(path).split("_steps")[0].split("_")[-1])
        except Exception:
            return 0

    latest = max(checkpoints, key=extract_steps)
    steps_done = extract_steps(latest)

    print(f"  [PPO] Found checkpoint: {os.path.basename(latest)} ({steps_done:,} steps)")
    model = PPO.load(latest, env=env)
    return model, steps_done


def load_ppo(ticker: str, env):
    """Load the final saved PPO model."""
    path = os.path.join(config.MODELS_DIR, f"ppo_{ticker}.zip")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved PPO model for {ticker} at {path}\n"
                                f"Run training first: python main.py --algo PPO")
    return PPO.load(path, env=env)