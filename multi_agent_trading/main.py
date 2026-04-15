import os
import sys
import subprocess
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import config
from modules.multi_agent_orchestrator import MultiAgentOrchestrator
from modules.signal_generator import SignalGenerator


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Trading Ecosystem")
    parser.add_argument("--algo", default=config.ALGORITHM, choices=["PPO", "DQN"])
    parser.add_argument("--tickers", nargs="+", default=config.TICKERS)
    parser.add_argument("--timesteps", type=int, default=config.PPO_TIMESTEPS)
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, load existing models")
    parser.add_argument("--dashboard", action="store_true",
                        help="Launch Streamlit dashboard after training")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════╗
║            Multi-Agent Trading Ecosystem Using RL            ║                                                            ║
╚══════════════════════════════════════════════════════════════╝
    """)

    orchestrator = MultiAgentOrchestrator(tickers=args.tickers, algorithm=args.algo)

    # Phase 1: Data ingestion & feature engineering
    orchestrator.load_and_prepare_data()

    if args.skip_train:
        # Phase 2 (alt): Load saved models
        orchestrator.load_all_agents()
    else:
        # Phase 2: Train all agents
        orchestrator.train_all_agents(timesteps=args.timesteps)

    # Phase 3: Backtest & validate
    orchestrator.backtest_all()

    # Phase 4: Signal generation
    sg = SignalGenerator()
    signals = sg.generate_signals(orchestrator.results)
    if not signals.empty:
        summary = sg.summarize_signals(signals)
        print("\n  Trade Signal Summary:")
        for ticker, s in summary.items():
            print(f"    {ticker}: {s['n_buys']} buys, {s['n_sells']} sells")

    print("\n" + "="*60)
    print("  ✅ Pipeline complete!")
    print("  → Results in:", config.RESULTS_DIR)
    print("  → Models in:", config.MODELS_DIR)
    print("\n  Launch dashboard:")
    print("    streamlit run dashboard/app.py")
    print("="*60 + "\n")

    if args.dashboard:
        subprocess.run(["streamlit", "run",
                        os.path.join(ROOT, "dashboard", "app.py")])


if __name__ == "__main__":
    main()
