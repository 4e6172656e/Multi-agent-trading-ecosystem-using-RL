"""
Module 7: Risk-Aware Reward Modeling
Computes dynamic risk-adjusted rewards with Sharpe, drawdown, and volatility.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def compute_reward(prev_value: float, curr_value: float, action: int,
                   portfolio_history: list) -> float:
    """
    Risk-adjusted reward combining:
    - Portfolio return
    - Sharpe ratio bonus
    - Drawdown penalty
    - Volatility penalty
    """
    if prev_value <= 0:
        return 0.0

    # Base return
    ret = (curr_value - prev_value) / prev_value

    if len(portfolio_history) < 5:
        return float(ret)

    pv = np.array(portfolio_history[-60:])  # rolling 60-step window
    returns = np.diff(pv) / (pv[:-1] + 1e-9)

    # Sharpe bonus
    if returns.std() > 1e-9:
        sharpe = returns.mean() / returns.std() * config.SHARPE_BONUS
    else:
        sharpe = 0.0

    # Drawdown penalty
    peak    = np.maximum.accumulate(pv)
    dd      = (peak[-1] - pv[-1]) / (peak[-1] + 1e-9)
    dd_pen  = dd * config.MAX_DRAWDOWN_PENALTY

    # Volatility penalty
    vol_pen = returns.std() * config.VOLATILITY_PENALTY

    # Transaction cost awareness (small penalty for excessive trading)
    trade_pen = 0.0001 if action in (1, 2) else 0.0

    reward = ret + sharpe - dd_pen - vol_pen - trade_pen
    return float(np.clip(reward, -1.0, 1.0))


def compute_portfolio_metrics(portfolio_history: list, risk_free_rate: float = 0.04):
    """Compute comprehensive portfolio performance metrics."""
    pv = np.array(portfolio_history)
    if len(pv) < 2:
        return {}

    returns = np.diff(pv) / (pv[:-1] + 1e-9)
    ann_returns = returns.mean() * 252
    ann_vol     = returns.std() * np.sqrt(252)
    sharpe      = (ann_returns - risk_free_rate) / (ann_vol + 1e-9)

    peak      = np.maximum.accumulate(pv)
    drawdowns = (peak - pv) / (peak + 1e-9)
    max_dd    = drawdowns.max()

    calmar = ann_returns / (max_dd + 1e-9)

    return {
        "total_return_pct":    (pv[-1]/pv[0] - 1) * 100,
        "annualized_return":   ann_returns * 100,
        "annualized_volatility": ann_vol * 100,
        "sharpe_ratio":        sharpe,
        "max_drawdown_pct":    max_dd * 100,
        "calmar_ratio":        calmar,
        "final_value":         pv[-1],
    }
