# Multi-Agent Trading Ecosystem Using Reinforcement Learning

> **Anna University | Team ID-05 | Project Work AD3811 | 2025-26**  
> Guided by Ms. R Kannamma M.E., (Ph.D) — HoD, Dept. of AI & Data Science  
> **Prathyusha Engineering College (Autonomous)**

---

## 🏗️ Architecture

```
Market Data (Yahoo Finance / yfinance)
        │
        ▼
  ┌─────────────────────┐
  │  Data Ingestion      │  → OHLCV for AAPL, MSFT, GOOGL
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Preprocessing       │  → Clean, split Train/Test
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Feature Engineering │  → RSI, MACD, SMA, EMA, BB, OBV...
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Trading Environment │  → Gym-compatible: BUY/SELL/HOLD
  │  (per ticker)        │    Portfolio tracking, tx costs
  └─────────────────────┘
        │
        ▼
  ┌══════════════════════════════════════════════╗
  ║   Multi-Agent Orchestrator                   ║
  ║  ┌──────────┐ ┌──────────┐ ┌──────────┐    ║
  ║  │ PPO/DQN  │ │ PPO/DQN  │ │ PPO/DQN  │    ║
  ║  │  AAPL    │ │  MSFT    │ │  GOOGL   │    ║
  ║  └──────────┘ └──────────┘ └──────────┘    ║
  ║  Centralized Training + Decentralized Exec   ║
  ╚══════════════════════════════════════════════╝
        │
        ▼
  ┌─────────────────────┐
  │  Risk-Aware Reward   │  → Sharpe bonus, DD penalty, Vol penalty
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Backtesting         │  → Walk-forward, vs Buy&Hold baseline
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Signal Generator    │  → BUY/SELL/HOLD signals + CSV log
  └─────────────────────┘
        │
        ▼
  ┌─────────────────────┐
  │  Streamlit Dashboard │  → Portfolio charts, signals, risk metrics
  └─────────────────────┘
```

---

## 📁 Project Structure

```
multi_agent_trading/
├── config.py                        # Central configuration
├── main.py                          # Quick-start pipeline
├── train.py                         # CLI training script
├── requirements.txt
├── modules/
│   ├── data_ingestion.py            # Yahoo Finance downloader (Module 1)
│   ├── preprocessing.py             # Cleaning, normalization (Module 2)
│   ├── feature_engineering.py       # RSI, MACD, BB, etc. (Module 3)
│   ├── trading_env.py               # Gymnasium env (Module 4)
│   ├── multi_agent_orchestrator.py  # MARL coordinator (Module 5 & 6)
│   ├── risk_reward.py               # Risk-adjusted reward (Module 7)
│   ├── backtesting.py               # Walk-forward testing (Module 8)
│   ├── signal_generator.py          # Trade signal export (Module 9)
│   └── agents/
│       ├── ppo_agent.py             # PPO via Stable-Baselines3
│       └── dqn_agent.py             # DQN via Stable-Baselines3
├── dashboard/
│   └── app.py                       # Streamlit dashboard
├── data/                            # Auto-downloaded market data
├── models/                          # Saved RL model weights
├── results/                         # Backtest results JSON/CSV
└── logs/                            # TensorBoard training logs
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train all agents (PPO on AAPL, MSFT, GOOGL)
```bash
python main.py --algo PPO --timesteps 200000
```

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

### 4. Use DQN instead
```bash
python main.py --algo DQN --timesteps 100000
```

### 5. Skip training (load existing models)
```bash
python main.py --skip-train --dashboard
```

---

## ⚙️ Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TICKERS` | `["AAPL","MSFT","GOOGL"]` | Assets to trade (1 agent per ticker) |
| `TRAIN_START/END` | 2020–2023 | Training period |
| `TEST_START/END` | 2024 | Backtesting period |
| `INITIAL_BALANCE` | $100,000 | Starting capital |
| `TRANSACTION_COST` | 0.1% | Slippage + fees |
| `ALGORITHM` | `PPO` | `PPO` or `DQN` |
| `PPO_TIMESTEPS` | 200,000 | Training steps per agent |
| `WINDOW_SIZE` | 20 | Observation look-back |

---

## 📊 Technical Indicators Used

| Indicator | Purpose |
|-----------|---------|
| RSI (14) | Momentum / overbought-oversold |
| MACD (12,26,9) | Trend direction & momentum |
| SMA (10, 50) | Short & long-term trend |
| EMA (20) | Exponential smoothing |
| Bollinger Bands (20,2) | Volatility bands |
| OBV | Volume momentum |
| VWAP | Volume-weighted average price |
| Log Return | Price change signal |
| Rolling Volatility | Risk measure |

---

## 🏆 Reward Function

```
reward = return + sharpe_bonus - drawdown_penalty - volatility_penalty - trade_cost
```

- **Return**: (current_value - prev_value) / prev_value
- **Sharpe Bonus**: 0.3 × rolling Sharpe ratio
- **Drawdown Penalty**: 0.5 × current drawdown
- **Volatility Penalty**: 0.2 × rolling std of returns
- Clipped to [-1, +1]

---

## 📈 Dashboard Features

- **Portfolio Value** — Agent vs Buy&Hold per ticker + combined portfolio
- **Agent Performance** — Metrics table: Return, Sharpe, Max DD, Calmar
- **Price & Signals** — Price chart with BUY/SELL markers + portfolio + reward
- **Trade Log** — Full signal log with color-coded actions
- **Risk Analysis** — Drawdown curves, return distributions, risk ratios

---

## 📦 Dependencies

- `yfinance` — Market data
- `stable-baselines3` — PPO & DQN implementations
- `gymnasium` — RL environment interface
- `ta` — Technical analysis indicators
- `streamlit` + `plotly` — Dashboard
- `torch` — Neural networks backend

---

*Project for academic purposes. Not financial advice.*
