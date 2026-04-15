"""
Multi-Agent Orchestrator
FIXED: Skips already-trained tickers automatically on resume
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from modules.data_ingestion import load_all_tickers
from modules.preprocessing import preprocess_pipeline
from modules.feature_engineering import add_technical_indicators
from modules.trading_env import TradingEnv
from modules.agents.ppo_agent import train_ppo, load_ppo
from modules.agents.dqn_agent import train_dqn, load_dqn
from modules.backtesting import backtest_agent
from modules.risk_reward import compute_portfolio_metrics


class MultiAgentOrchestrator:

    def __init__(self, tickers: List[str] = None, algorithm: str = None):
        self.tickers   = tickers or config.TICKERS
        self.algorithm = algorithm or config.ALGORITHM
        self.agents:      Dict[str, object]       = {}
        self.envs_train:  Dict[str, TradingEnv]   = {}
        self.envs_test:   Dict[str, TradingEnv]   = {}
        self.train_data:  Dict[str, pd.DataFrame] = {}
        self.test_data:   Dict[str, pd.DataFrame] = {}
        self.results:     Dict[str, dict]          = {}
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        os.makedirs(config.LOGS_DIR, exist_ok=True)

    # ── Phase 1: Data ──────────────────────────────────────────────────────────
    def load_and_prepare_data(self):
        print("\n" + "="*60)
        print("PHASE 1 — Data Ingestion & Feature Engineering")
        print("="*60)
        raw = load_all_tickers(self.tickers, config.TRAIN_START, config.TEST_END)
        for ticker, df in raw.items():
            print(f"\n  Processing {ticker}...")
            df_feat = add_technical_indicators(df)
            train, test = preprocess_pipeline(
                df_feat,
                config.TRAIN_START, config.TRAIN_END,
                config.TEST_START,  config.TEST_END,
            )
            self.train_data[ticker] = train
            self.test_data[ticker]  = test
            self.envs_train[ticker] = TradingEnv(train, ticker=ticker, mode="train")
            self.envs_test[ticker]  = TradingEnv(test,  ticker=ticker, mode="test")
        print(f"\n  ✓ Data ready for {len(self.tickers)} agents.")

    # ── Phase 2: Train ─────────────────────────────────────────────────────────
    def train_all_agents(self, timesteps: int = None):
        print("\n" + "="*60)
        print(f"PHASE 2 — Multi-Agent Training ({self.algorithm})")
        print("="*60)

        for ticker in self.tickers:
            final_path = os.path.join(config.MODELS_DIR, f"{self.algorithm.lower()}_{ticker}.zip")

            # ── Skip if already fully trained ──────────────────────────────────
            if os.path.exists(final_path):
                print(f"\n  ─── Agent: {ticker} — ALREADY TRAINED, loading ───")
                env = self.envs_test[ticker]
                if self.algorithm == "PPO":
                    self.agents[ticker] = load_ppo(ticker, env)
                else:
                    self.agents[ticker] = load_dqn(ticker, env)
                continue

            print(f"\n  ─── Agent: {ticker} ───")
            env_train = self.envs_train[ticker]
            eval_env  = TradingEnv(self.test_data[ticker], ticker=ticker, mode="test")

            try:
                if self.algorithm == "PPO":
                    model = train_ppo(env_train, ticker,
                                      timesteps=timesteps,
                                      eval_env=eval_env)
                elif self.algorithm == "DQN":
                    model = train_dqn(env_train, ticker, timesteps=timesteps)
                else:
                    raise ValueError(f"Unknown algorithm: {self.algorithm}")

                self.agents[ticker] = model
                self.envs_train[ticker].reset()

            except Exception as e:
                print(f"\n  ⚠️  ERROR training {ticker}: {e}")
                print(f"  Checkpoint saved — re-run main.py to resume from where it stopped.\n")
                raise   # re-raise so user sees the full traceback

        print(f"\n  ✓ All {len(self.tickers)} agents ready.")

    # ── Phase 3: Load saved agents ─────────────────────────────────────────────
    def load_all_agents(self):
        print("\n[Orchestrator] Loading pre-trained agents...")
        for ticker in self.tickers:
            env = self.envs_test[ticker]
            if self.algorithm == "PPO":
                self.agents[ticker] = load_ppo(ticker, env)
            elif self.algorithm == "DQN":
                self.agents[ticker] = load_dqn(ticker, env)
        print(f"  ✓ Loaded {len(self.agents)} agents.")

    # ── Phase 4: Backtest ──────────────────────────────────────────────────────
    def backtest_all(self):
        print("\n" + "="*60)
        print("PHASE 3 — Backtesting & Signal Generation")
        print("="*60)
        for ticker in self.tickers:
            if ticker not in self.agents:
                print(f"  ⚠️  No trained agent for {ticker}, skipping backtest.")
                continue
            print(f"\n  ─── Backtesting: {ticker} ───")
            model  = self.agents[ticker]
            env    = TradingEnv(self.test_data[ticker], ticker=ticker, mode="test")
            result = backtest_agent(model, env, ticker)
            self.results[ticker] = result
            m = result["metrics"]
            print(f"  Return: {m.get('total_return_pct',0):.2f}% | "
                  f"Sharpe: {m.get('sharpe_ratio',0):.3f} | "
                  f"MaxDD: {m.get('max_drawdown_pct',0):.2f}%")

        self._save_results()
        if len(self.results) > 1:
            self._print_portfolio_summary()

    # ── Portfolio summary ──────────────────────────────────────────────────────
    def _print_portfolio_summary(self):
        print("\n" + "="*60)
        print("PORTFOLIO SUMMARY (Equal-Weighted Multi-Agent)")
        print("="*60)
        all_pv = []
        for ticker, res in self.results.items():
            if ticker.startswith("__"):
                continue
            pv = np.array(res.get("portfolio_history", []))
            if len(pv) > 0:
                all_pv.append(pv / pv[0])

        if not all_pv:
            return

        min_len  = min(len(x) for x in all_pv)
        combined = np.mean([x[:min_len] for x in all_pv], axis=0)
        combined_abs = combined * config.INITIAL_BALANCE
        metrics  = compute_portfolio_metrics(combined_abs.tolist())

        print(f"\n  {'Total Return:':<30} {metrics.get('total_return_pct',0):>8.2f}%")
        print(f"  {'Annualized Return:':<30} {metrics.get('annualized_return',0):>8.2f}%")
        print(f"  {'Annualized Volatility:':<30} {metrics.get('annualized_volatility',0):>8.2f}%")
        print(f"  {'Sharpe Ratio:':<30} {metrics.get('sharpe_ratio',0):>8.3f}")
        print(f"  {'Max Drawdown:':<30} {metrics.get('max_drawdown_pct',0):>8.2f}%")
        print(f"  {'Calmar Ratio:':<30} {metrics.get('calmar_ratio',0):>8.3f}")
        print(f"  {'Final Portfolio Value:':<30} ${metrics.get('final_value',0):>10,.2f}")

        self.results["__portfolio__"] = {
            "combined_pv": combined_abs.tolist(),
            "metrics": metrics,
        }
        self._save_results()

    def _save_results(self):
        path = os.path.join(config.RESULTS_DIR, "backtest_results.json")
        serializable = {}
        for k, v in self.results.items():
            serializable[k] = {
                key: (val if not isinstance(val, np.ndarray) else val.tolist())
                for key, val in v.items()
            }
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"\n  ✓ Results saved → {path}")

    def get_live_signals(self):
        signals = {}
        for ticker, model in self.agents.items():
            env = self.envs_test.get(ticker)
            if env is None:
                continue
            obs, _ = env.reset()
            done = False
            last_action = 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, info = env.step(int(action))
                last_action = int(action)
            signals[ticker] = {
                "action": config.ACTIONS[last_action],
                "action_id": last_action,
                "portfolio_value": info["portfolio_value"],
                "last_price": info["price"],
            }
        return signals