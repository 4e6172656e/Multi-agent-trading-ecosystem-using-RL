"""
Module 4: Custom Trading Environment (Gymnasium-compatible)
Actions: 0=HOLD, 1=BUY, 2=SELL
FIXED: Out-of-bounds step access + safe terminal state handling
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from modules.feature_engineering import get_feature_columns, build_state
from modules.risk_reward import compute_reward


class TradingEnv(gym.Env):
    """Single-asset trading environment for RL agent."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, ticker: str = "STOCK",
                 initial_balance: float = None, mode: str = "train"):
        super().__init__()
        self.df      = df.reset_index(drop=True)
        self.ticker  = ticker
        self.mode    = mode

        self.feature_cols = get_feature_columns(df)
        self.n_features   = len(self.feature_cols) * config.WINDOW_SIZE

        self.action_space      = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.n_features,), dtype=np.float32
        )

        # precompute max valid index
        self._max_step = len(self.df) - 1

        self._reset_state()

    # ── Gym Interface ─────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {}

    def step(self, action):
        # ── SAFETY CLAMP: never go out of bounds ──────────────────────────────
        self.current_step = min(self.current_step, self._max_step)

        current_price  = float(self.df["close"].iloc[self.current_step])
        prev_portfolio = self._portfolio_value(current_price)

        self._execute_action(int(action), current_price)

        self.current_step += 1

        # ── Terminal check BEFORE accessing next index ─────────────────────────
        done = self.current_step >= self._max_step

        # Clamp next step so iloc never goes OOB
        safe_next = min(self.current_step, self._max_step)
        next_price     = float(self.df["close"].iloc[safe_next])
        next_portfolio = self._portfolio_value(next_price)

        reward = compute_reward(
            prev_value=prev_portfolio,
            curr_value=next_portfolio,
            action=int(action),
            portfolio_history=self.portfolio_history,
        )

        self.portfolio_history.append(next_portfolio)
        self.action_history.append(int(action))
        self.price_history.append(next_price)

        obs  = self._get_obs()
        info = {
            "portfolio_value": next_portfolio,
            "balance": self.balance,
            "shares": self.shares,
            "action": config.ACTIONS[int(action)],
            "price": next_price,
            "step": self.current_step,
        }
        return obs, float(reward), done, False, info

    def render(self, mode="human"):
        price = float(self.df["close"].iloc[min(self.current_step, self._max_step)])
        pv    = self._portfolio_value(price)
        print(f"[{self.ticker}] Step {self.current_step:4d} | "
              f"Price: ${price:8.2f} | Portfolio: ${pv:10.2f} | "
              f"Cash: ${self.balance:10.2f} | Shares: {self.shares:.4f}")

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _reset_state(self):
        self.balance           = config.INITIAL_BALANCE
        self.shares            = 0.0
        self.current_step      = config.WINDOW_SIZE
        self.portfolio_history = [self.balance]
        self.action_history    = []
        self.price_history     = []
        self.buy_price         = 0.0

    def _get_obs(self):
        safe = min(self.current_step, self._max_step)
        return build_state(self.df, safe)

    def _portfolio_value(self, price):
        return self.balance + self.shares * price

    def _execute_action(self, action, price):
        if action == 1:   # BUY
            invest = self.balance * config.MAX_POSITION_RATIO
            if invest > 0 and price > 0:
                shares_bought = invest / (price * (1 + config.TRANSACTION_COST))
                self.shares  += shares_bought
                self.balance -= invest
                self.buy_price = price

        elif action == 2:  # SELL
            if self.shares > 0:
                proceeds      = self.shares * price * (1 - config.TRANSACTION_COST)
                self.balance += proceeds
                self.shares   = 0.0
                self.buy_price = 0.0

    def get_metrics(self):
        if not self.portfolio_history:
            return {}
        pv      = np.array(self.portfolio_history)
        returns = np.diff(pv) / (pv[:-1] + 1e-9)
        total_return = (pv[-1] / pv[0] - 1) * 100
        sharpe  = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(252) if len(returns) > 1 else 0
        peak    = np.maximum.accumulate(pv)
        drawdown = ((peak - pv) / (peak + 1e-9))
        max_dd  = drawdown.max() * 100
        return {
            "ticker":            self.ticker,
            "final_value":       float(pv[-1]),
            "total_return":      float(total_return),
            "sharpe_ratio":      float(sharpe),
            "max_drawdown":      float(max_dd),
            "n_buys":            self.action_history.count(1),
            "n_sells":           self.action_history.count(2),
            "n_holds":           self.action_history.count(0),
            "portfolio_history": pv.tolist(),
            "action_history":    self.action_history,
            "price_history":     self.price_history,
        }