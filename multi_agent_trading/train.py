"""
train.py - Full training pipeline entry point
Run: python train.py [--algo PPO|DQN] [--tickers AAPL MSFT GOOGL]
"""
import argparse
import sys
import config
from modules.multi_agent_orchestrator import MultiAgentOrchestrator
from modules.signal_generator import SignalGenerator


def main(args):
    print("\n" + "╔"+"═"*58+"╗")
    print("║  Multi-Agent Trading Ecosystem — RL Training Pipeline  ║")
    print("╚"+"═"*58+"╝")
    print(f"  Algorithm : {args.algo}")
    print(f"  Tickers   : {args.tickers}")
    print(f"  Timesteps : {args.timesteps:,}")

    orchestrator = MultiAgentOrchestrator(
        tickers=args.tickers,
        algorithm=args.algo,
    )

    # Phase 1: Data
    orchestrator.load_and_prepare_data()

    # Phase 2: Train
    orchestrator.train_all_agents(timesteps=args.timesteps)

    # Phase 3: Backtest
    orchestrator.backtest_all()

    # Phase 4: Signals
    sg = SignalGenerator()
    signals_df = sg.generate_signals(orchestrator.results)
    if not signals_df.empty:
        summary = sg.summarize_signals(signals_df)
        print("\n  Signal Summary:")
        for ticker, s in summary.items():
            print(f"    {ticker}: {s['n_buys']} buys | {s['n_sells']} sells | "
                  f"Total PnL: ${s['total_pnl']:,.2f}")

    print("\n  ✓ Training complete! Run the dashboard with:")
    print("    streamlit run dashboard/app.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent Trading RL Trainer")
    parser.add_argument("--algo", default=config.ALGORITHM, choices=["PPO","DQN"],
                        help="RL algorithm to use")
    parser.add_argument("--tickers", nargs="+", default=config.TICKERS,
                        help="Ticker symbols to trade")
    parser.add_argument("--timesteps", type=int, default=config.PPO_TIMESTEPS,
                        help="Training timesteps per agent")
    args = parser.parse_args()
    main(args)
