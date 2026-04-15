"""
Module 9: Trade Execution & Signal Generation
Generates Buy/Sell/Hold signals and logs trades.
"""
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class SignalGenerator:
    """Generates and logs trading signals from agent policies."""

    def __init__(self):
        self.signals_log = []
        os.makedirs(config.RESULTS_DIR, exist_ok=True)

    def generate_signals(self, results: dict) -> pd.DataFrame:
        """Convert backtest results into a clean signals dataframe."""
        all_signals = []

        for ticker, res in results.items():
            if ticker.startswith("__"):
                continue
            trades = pd.DataFrame(res.get("trades", []))
            if trades.empty:
                continue
            trades["ticker"] = ticker
            # Filter to only BUY/SELL
            active = trades[trades["action"].isin(["BUY", "SELL"])].copy()
            active["pnl"] = active["portfolio_value"].diff()
            all_signals.append(active)

        if not all_signals:
            return pd.DataFrame()

        signals_df = pd.concat(all_signals, ignore_index=True)
        signals_df = signals_df[["step", "ticker", "action", "price",
                                  "portfolio_value", "pnl", "reward"]]
        signals_df.rename(columns={"step": "bar"}, inplace=True)

        # Save
        out = os.path.join(config.RESULTS_DIR, "trade_signals.csv")
        signals_df.to_csv(out, index=False)
        print(f"  [Signals] {len(signals_df)} signals saved → {out}")
        return signals_df

    def summarize_signals(self, signals_df: pd.DataFrame) -> dict:
        """Summarize signal statistics per ticker."""
        if signals_df.empty:
            return {}
        summary = {}
        for ticker, grp in signals_df.groupby("ticker"):
            buys  = grp[grp["action"]=="BUY"]
            sells = grp[grp["action"]=="SELL"]
            summary[ticker] = {
                "n_buys":  len(buys),
                "n_sells": len(sells),
                "avg_buy_price":  float(buys["price"].mean()) if not buys.empty else 0,
                "avg_sell_price": float(sells["price"].mean()) if not sells.empty else 0,
                "total_pnl":      float(grp["pnl"].sum()),
            }
        return summary

    def log_signal(self, ticker: str, action: str, price: float, portfolio_value: float):
        """Real-time signal logging (for live mode)."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "ticker": ticker,
            "action": action,
            "price": price,
            "portfolio_value": portfolio_value,
        }
        self.signals_log.append(entry)
        print(f"  [Signal] {ticker} → {action} @ ${price:.2f} | PV: ${portfolio_value:,.2f}")

    def save_signal_log(self):
        out = os.path.join(config.RESULTS_DIR, "live_signal_log.json")
        with open(out, "w") as f:
            json.dump(self.signals_log, f, indent=2)
