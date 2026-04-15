"""
Module 8: Backtesting & Validation
Walk-forward evaluation with baseline comparisons.
"""
import numpy as np
import pandas as pd
from typing import Dict
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from modules.risk_reward import compute_portfolio_metrics


def backtest_agent(model, env, ticker: str) -> Dict:
    """Run agent on test environment and collect full trade history."""
    obs, _ = env.reset()
    done = False
    step_results = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(int(action))
        step_results.append({
            "step": info["step"],
            "price": info["price"],
            "action": info["action"],
            "portfolio_value": info["portfolio_value"],
            "balance": info["balance"],
            "shares": info["shares"],
            "reward": reward,
        })

    df_trades = pd.DataFrame(step_results)
    pv_list   = df_trades["portfolio_value"].tolist()
    metrics   = compute_portfolio_metrics([config.INITIAL_BALANCE] + pv_list)

    # Buy & Hold baseline
    prices = df_trades["price"].values
    bh_shares = config.INITIAL_BALANCE / prices[0]
    bh_pv     = bh_shares * prices
    bh_metrics = compute_portfolio_metrics([config.INITIAL_BALANCE] + bh_pv.tolist())

    print(f"    Buy&Hold Return: {bh_metrics.get('total_return_pct',0):.2f}% | "
          f"Agent Return: {metrics.get('total_return_pct',0):.2f}%")

    return {
        "ticker":           ticker,
        "trades":           df_trades.to_dict("records"),
        "portfolio_history": [config.INITIAL_BALANCE] + pv_list,
        "bh_history":       [config.INITIAL_BALANCE] + bh_pv.tolist(),
        "metrics":          metrics,
        "bh_metrics":       bh_metrics,
    }


def walk_forward_test(model, env, n_windows: int = 4) -> list:
    """
    Walk-forward validation: split test data into n_windows
    and evaluate agent sequentially on each.
    """
    df = env.df
    window_size = len(df) // n_windows
    window_results = []

    from modules.trading_env import TradingEnv

    for i in range(n_windows):
        start = i * window_size
        end   = (i + 1) * window_size if i < n_windows - 1 else len(df)
        df_window = df.iloc[start:end].copy()
        if len(df_window) < config.WINDOW_SIZE + 5:
            continue
        env_w  = TradingEnv(df_window, ticker=env.ticker, mode="test")
        result = backtest_agent(model, env_w, env.ticker)
        result["window"] = i + 1
        window_results.append(result)
        print(f"    Window {i+1}/{n_windows}: "
              f"Return={result['metrics'].get('total_return_pct',0):.2f}%")

    return window_results
