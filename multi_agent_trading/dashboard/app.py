"""
dashboard/app.py - Interactive Streamlit Dashboard
Run: streamlit run dashboard/app.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Ensure project root is in path ───────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import config

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Trading Ecosystem",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Syne:wght@400;700;800&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">

<style>
    /* ── Global Reset & Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── App background ── */
    .stApp {
        background-color: #080c12;
        background-image:
            radial-gradient(ellipse 80% 50% at 50% -20%, rgba(0, 255, 150, 0.05) 0%, transparent 60%),
            linear-gradient(180deg, #080c12 0%, #0a0f1a 100%);
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 2rem 3rem 4rem; max-width: 1600px; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #0b101a !important;
        border-right: 1px solid rgba(0,255,150,0.08);
    }
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #00ff96;
        font-family: 'Syne', sans-serif;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-size: 0.8rem;
    }

    /* ── Page Title ── */
    .page-title {
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: 2.6rem;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #00ff96 0%, #00d4ff 60%, #b87fff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }

    .page-subtitle {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        color: rgba(255,255,255,0.35);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 2rem;
    }

    /* ── Live badge ── */
    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(0,255,150,0.1);
        border: 1px solid rgba(0,255,150,0.3);
        border-radius: 999px;
        padding: 4px 14px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #00ff96;
        letter-spacing: 0.1em;
        margin-bottom: 2rem;
    }
    .live-dot {
        width: 7px;
        height: 7px;
        background: #00ff96;
        border-radius: 50%;
        animation: pulse 1.6s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.4; transform: scale(0.7); }
    }

    /* ── KPI Cards ── */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 14px;
        margin-bottom: 2.5rem;
    }
    .kpi-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 22px 18px 18px;
        position: relative;
        overflow: hidden;
        transition: border-color 0.25s, transform 0.25s;
        cursor: default;
    }
    .kpi-card:hover {
        border-color: rgba(0,255,150,0.25);
        transform: translateY(-2px);
    }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        border-radius: 16px 16px 0 0;
    }
    .kpi-card.green::before  { background: linear-gradient(90deg, #00ff96, transparent); }
    .kpi-card.red::before    { background: linear-gradient(90deg, #ff4466, transparent); }
    .kpi-card.blue::before   { background: linear-gradient(90deg, #00d4ff, transparent); }
    .kpi-card.yellow::before { background: linear-gradient(90deg, #ffe066, transparent); }
    .kpi-card.purple::before { background: linear-gradient(90deg, #b87fff, transparent); }

    .kpi-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.85rem;
        font-weight: 600;
        line-height: 1;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.72rem;
        font-weight: 500;
        color: rgba(255,255,255,0.4);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 6px;
    }
    .kpi-hint {
        font-family: 'Inter', sans-serif;
        font-size: 0.68rem;
        color: rgba(255,255,255,0.22);
        line-height: 1.4;
    }
    .color-green  { color: #00ff96; }
    .color-red    { color: #ff4466; }
    .color-blue   { color: #00d4ff; }
    .color-yellow { color: #ffe066; }
    .color-purple { color: #b87fff; }

    /* ── Insight Boxes ── */
    .insight-box {
        background: rgba(0, 212, 255, 0.04);
        border: 1px solid rgba(0, 212, 255, 0.15);
        border-left: 3px solid #00d4ff;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 14px 0 22px;
        font-size: 0.82rem;
        color: rgba(255,255,255,0.6);
        line-height: 1.6;
    }
    .insight-box strong { color: #00d4ff; }
    .insight-box .insight-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #00d4ff;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }

    .warn-box {
        background: rgba(255, 224, 102, 0.04);
        border: 1px solid rgba(255, 224, 102, 0.15);
        border-left: 3px solid #ffe066;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin: 14px 0 22px;
        font-size: 0.82rem;
        color: rgba(255,255,255,0.6);
        line-height: 1.6;
    }
    .warn-box strong { color: #ffe066; }

    /* ── Section Headers ── */
    .section-header {
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1.1rem;
        color: #fff;
        letter-spacing: -0.01em;
        margin-bottom: 0.3rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .section-header .tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        background: rgba(0,255,150,0.1);
        color: #00ff96;
        border: 1px solid rgba(0,255,150,0.25);
        border-radius: 6px;
        padding: 2px 8px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .section-desc {
        font-size: 0.8rem;
        color: rgba(255,255,255,0.35);
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 4px;
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        color: rgba(255,255,255,0.4);
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        font-weight: 500;
        padding: 8px 16px;
        transition: all 0.2s;
    }
    .stTabs [data-baseweb="tab"]:hover { color: rgba(255,255,255,0.7); }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: rgba(0,255,150,0.12) !important;
        color: #00ff96 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }

    /* ── DataFrames ── */
    .stDataFrame {
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    /* ── Dividers ── */
    hr { border-color: rgba(255,255,255,0.06) !important; margin: 2rem 0 !important; }

    /* ── Buttons ── */
    .stButton button {
        background: rgba(0,255,150,0.08) !important;
        border: 1px solid rgba(0,255,150,0.25) !important;
        color: #00ff96 !important;
        border-radius: 10px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.05em !important;
        transition: all 0.2s !important;
    }
    .stButton button:hover {
        background: rgba(0,255,150,0.16) !important;
        transform: translateY(-1px);
    }

    /* ── Legend annotations ── */
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        margin: 10px 0 20px;
        font-size: 0.78rem;
        color: rgba(255,255,255,0.5);
        font-family: 'IBM Plex Mono', monospace;
    }
    .legend-item { display: flex; align-items: center; gap: 6px; }
    .legend-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
    .legend-line { width: 20px; height: 2px; flex-shrink: 0; }

    /* ── Footer ── */
    .footer {
        text-align: center;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        color: rgba(255,255,255,0.15);
        letter-spacing: 0.1em;
        padding-top: 1rem;
    }

    /* ── Metric table legend ── */
    .metric-legend-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 16px 0 24px;
    }
    .metric-legend-item {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 12px 14px;
    }
    .metric-legend-name {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #00d4ff;
        margin-bottom: 4px;
    }
    .metric-legend-desc {
        font-size: 0.72rem;
        color: rgba(255,255,255,0.4);
        line-height: 1.4;
    }
    .good { color: #00ff96; font-weight: 500; }
    .bad  { color: #ff4466; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    path = os.path.join(ROOT, config.RESULTS_DIR, "backtest_results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

@st.cache_data
def load_signals():
    path = os.path.join(ROOT, config.RESULTS_DIR, "trade_signals.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)

@st.cache_data
def load_market_data(ticker):
    for period in [f"{config.TEST_START}_{config.TEST_END}",
                   f"{config.TRAIN_START}_{config.TRAIN_END}"]:
        path = os.path.join(ROOT, config.DATA_DIR, f"{ticker}_{period}.parquet")
        if os.path.exists(path):
            return pd.read_parquet(path)
    return None

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono, monospace", color="rgba(255,255,255,0.6)", size=11),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)", tickcolor="rgba(255,255,255,0.2)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)", tickcolor="rgba(255,255,255,0.2)"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
        hoverlabel=dict(bgcolor="#0f1923", bordercolor="rgba(0,255,150,0.3)", font=dict(family="IBM Plex Mono")),
    )
)

with st.sidebar:
    st.markdown("""
    <div style="padding:20px 4px 12px;">
        <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:1.1rem;
                    background:linear-gradient(135deg,#00ff96,#00d4ff);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            MARL Dashboard
        </div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                    color:rgba(255,255,255,0.3);letter-spacing:0.12em;margin-top:2px;">
            MULTI-AGENT RL TRADING
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## ⚙️ Configuration")
    selected_tickers = st.multiselect("Agents / Tickers",
                                       config.TICKERS,
                                       default=config.TICKERS)
    show_bh = st.checkbox("Show Buy & Hold Baseline", value=True)
    show_signals = st.checkbox("Show Trade Signals", value=True)
    st.divider()

    st.markdown("### Test Period")
    st.info(f"**{config.TEST_START}** → **{config.TEST_END}**")
    st.markdown("### Initial Capital")
    st.info(f"**₹{config.INITIAL_BALANCE:,.0f}**")
    st.divider()

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    if st.button("🚀 Retrain Agents", use_container_width=True):
        with st.spinner("Training... (this may take several minutes)"):
            os.system(f"cd {ROOT} && python train.py &")
        st.success("Training started in background!")

    st.markdown("""
    <div style="margin-top:2rem;padding:12px;background:rgba(255,255,255,0.03);
                border-radius:10px;border:1px solid rgba(255,255,255,0.06);">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                    color:rgba(255,255,255,0.3);letter-spacing:0.1em;margin-bottom:8px;">
            ABOUT
        </div>
        <div style="font-size:0.73rem;color:rgba(255,255,255,0.35);line-height:1.5;">
            Each agent is an independent RL model trained on a single stock ticker.
            The combined portfolio aggregates all agent positions.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-title">Multi-Agent Trading Ecosystem</div>
<div class="page-subtitle">Reinforcement Learning · PPO / DQN · Live Backtest Dashboard</div>
<div class="live-badge"><span class="live-dot"></span>BACKTEST MODE · RESULTS LOADED</div>
""", unsafe_allow_html=True)

results = load_results()
signals_df = load_signals()

if results is None:
    st.markdown("""
    <div class="warn-box">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#ffe066;
                    letter-spacing:0.1em;text-transform:uppercase;margin-bottom:6px;">
            ⚠ No results found
        </div>
        Run <code>python train.py</code> first to generate backtest data.
    </div>
    """, unsafe_allow_html=True)
    st.code("python train.py --algo PPO --tickers AAPL MSFT GOOGL --timesteps 200000",
            language="bash")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# KPI Cards — Portfolio Level
# ─────────────────────────────────────────────────────────────────────────────
portfolio_data = results.get("__portfolio__", {})
port_metrics   = portfolio_data.get("metrics", {})

total_ret  = port_metrics.get('total_return_pct', 0)
sharpe     = port_metrics.get('sharpe_ratio', 0)
max_dd     = port_metrics.get('max_drawdown_pct', 0)
ann_vol    = port_metrics.get('annualized_volatility', 0)
final_val  = port_metrics.get('final_value', 0)

ret_color  = "green" if total_ret >= 0 else "red"
sr_color   = "green" if sharpe > 1 else ("yellow" if sharpe > 0 else "red")
dd_color   = "red"
vol_color  = "blue"
val_color  = "purple"

st.markdown(f"""
<div class="kpi-grid">
  <div class="kpi-card {ret_color}">
    <div class="kpi-label">Total Return</div>
    <div class="kpi-value color-{ret_color}">{total_ret:.2f}%</div>
    <div class="kpi-hint">Profit/loss vs. initial capital of ₹{config.INITIAL_BALANCE:,.0f}. Positive = portfolio grew.</div>
  </div>
  <div class="kpi-card {sr_color}">
    <div class="kpi-label">Sharpe Ratio</div>
    <div class="kpi-value color-{sr_color}">{sharpe:.3f}</div>
    <div class="kpi-hint">Return per unit of risk. &gt;1 is good, &gt;2 is excellent, &lt;0 means losses.</div>
  </div>
  <div class="kpi-card {dd_color}">
    <div class="kpi-label">Max Drawdown</div>
    <div class="kpi-value color-{dd_color}">{max_dd:.2f}%</div>
    <div class="kpi-hint">Worst peak-to-trough decline. Lower is safer — measures downside risk.</div>
  </div>
  <div class="kpi-card {vol_color}">
    <div class="kpi-label">Annualised Vol</div>
    <div class="kpi-value color-{vol_color}">{ann_vol:.2f}%</div>
    <div class="kpi-hint">How wildly the portfolio swings year-over-year. Lower = steadier returns.</div>
  </div>
  <div class="kpi-card {val_color}">
    <div class="kpi-label">Final Value</div>
    <div class="kpi-value color-{val_color}">₹{final_val:,.0f}</div>
    <div class="kpi-hint">Portfolio value at end of test period across all agents combined.</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  Portfolio Value",
    "🤖  Agent Performance",
    "📉  Price & Signals",
    "🎯  Trade Log",
    "📐  Risk Analysis",
])

COLORS = ["#00ff96", "#00d4ff", "#b87fff", "#ffe066", "#ff6b6b", "#ff9f43"]

# ─── Tab 1: Portfolio Value ────────────────────────────────────────────────
with tab1:
    st.markdown("""
    <div class="section-header">Portfolio Value Over Time <span class="tag">Test Period</span></div>
    <div class="section-desc">Tracks how much each agent's portfolio is worth at every trading step across the test period.</div>
    """, unsafe_allow_html=True)

    fig = go.Figure()

    for i, ticker in enumerate(selected_tickers):
        res = results.get(ticker)
        if not res:
            continue
        pv = res.get("portfolio_history", [])
        if not pv:
            continue
        fig.add_trace(go.Scatter(
            y=pv, name=f"{ticker} (Agent)",
            line=dict(color=COLORS[i % len(COLORS)], width=2.5),
            hovertemplate=f"<b>{ticker} Agent</b><br>Day %{{x}}<br>Value: ₹%{{y:,.0f}}<extra></extra>",
        ))
        if show_bh:
            bh = res.get("bh_history", [])
            if bh:
                fig.add_trace(go.Scatter(
                    y=bh, name=f"{ticker} (Buy&Hold)",
                    line=dict(color=COLORS[i % len(COLORS)], width=1.5, dash="dot"),
                    opacity=0.5,
                    hovertemplate=f"<b>{ticker} B&H</b><br>Day %{{x}}<br>Value: ₹%{{y:,.0f}}<extra></extra>",
                ))

    if portfolio_data.get("combined_pv"):
        fig.add_trace(go.Scatter(
            y=portfolio_data["combined_pv"], name="Combined Portfolio",
            line=dict(color="#ff4466", width=3, dash="dash"),
            hovertemplate="<b>Combined</b><br>Day %{x}<br>Value: ₹%{y:,.0f}<extra></extra>",
        ))

    fig.add_hline(y=config.INITIAL_BALANCE, line_dash="dot",
                  line_color="rgba(255,255,255,0.2)",
                  annotation_text="Initial Capital",
                  annotation_font=dict(color="rgba(255,255,255,0.4)", size=10))

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        height=480,
        xaxis_title="Trading Day",
        yaxis_title="Portfolio Value (₹)",
        hovermode="x unified",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─── Tab 2: Agent Performance ─────────────────────────────────────────────
with tab2:
    st.markdown("""
    <div class="section-header">Individual Agent Metrics <span class="tag">Comparison</span></div>
    <div class="section-desc">Side-by-side performance breakdown for each trained RL agent vs. the passive buy-and-hold strategy.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-legend-grid">
        <div class="metric-legend-item">
            <div class="metric-legend-name">Agent Return vs B&H Return</div>
            <div class="metric-legend-desc">Agent minus passive holding. If Agent > B&H, the AI added genuine value over doing nothing.</div>
        </div>
        <div class="metric-legend-item">
            <div class="metric-legend-name">Sharpe Ratio</div>
            <div class="metric-legend-desc">Risk-adjusted return. <span class="good">&gt;1.0 excellent</span>, <span class="good">&gt;0 decent</span>, <span class="bad">&lt;0 losing</span>. Formula: (Return − Risk-free) ÷ Std Dev.</div>
        </div>
        <div class="metric-legend-item">
            <div class="metric-legend-name">Max Drawdown</div>
            <div class="metric-legend-desc">Worst loss from a portfolio peak. A 20% drawdown means the value fell 20% from its highest point before recovering.</div>
        </div>
        <div class="metric-legend-item">
            <div class="metric-legend-name">Calmar Ratio</div>
            <div class="metric-legend-desc">Annual return ÷ Max Drawdown. <span class="good">&gt;1 good</span>. Rewards high return with low worst-case loss.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    rows = []
    for ticker in selected_tickers:
        res = results.get(ticker)
        if not res:
            continue
        m    = res.get("metrics", {})
        bh_m = res.get("bh_metrics", {})
        rows.append({
            "Ticker":       ticker,
            "Agent Return": f"{m.get('total_return_pct',0):.2f}%",
            "B&H Return":   f"{bh_m.get('total_return_pct',0):.2f}%",
            "Sharpe":       f"{m.get('sharpe_ratio',0):.3f}",
            "Max DD":       f"{m.get('max_drawdown_pct',0):.2f}%",
            "Ann. Vol":     f"{m.get('annualized_volatility',0):.2f}%",
            "Calmar":       f"{m.get('calmar_ratio',0):.3f}",
            "Final Value":  f"₹{m.get('final_value',0):,.0f}",
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("""
    <div class="section-header">Action Distribution <span class="tag">Per Agent</span></div>
    <div class="section-desc">How often each agent chose to BUY, SELL, or HOLD throughout the test period. A healthy agent should not be over-trading.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        <div class="insight-title">📖 What to look for</div>
        <strong>Excessive BUY/SELL</strong> with no HOLD suggests the agent is overtrading — racking up transaction costs.
        A good agent is <strong>selective</strong>: high HOLD frequency with well-timed BUY/SELL entries.
        If SELL dominates, the agent may have learned a pessimistic or short-biased policy.
    </div>
    """, unsafe_allow_html=True)

    fig2 = go.Figure()
    action_colors = {"HOLD": "rgba(255,255,255,0.3)", "BUY": "#00ff96", "SELL": "#ff4466"}
    for ticker in selected_tickers:
        res = results.get(ticker)
        if not res:
            continue
        trades = pd.DataFrame(res.get("trades", []))
        if trades.empty:
            continue
        counts = trades["action"].value_counts()
        for action in ["HOLD", "BUY", "SELL"]:
            cnt = counts.get(action, 0)
            fig2.add_trace(go.Bar(
                name=f"{action}", x=[ticker], y=[cnt],
                text=[f"{cnt}"],
                textposition="outside",
                marker_color=action_colors[action],
                showlegend=ticker == selected_tickers[0],
                hovertemplate=f"<b>{ticker} — {action}</b><br>Count: {cnt}<extra></extra>",
            ))

    fig2.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        barmode="group",
        height=360,
        xaxis_title="Agent",
        yaxis_title="Number of Actions",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ─── Tab 3: Price & Signals ────────────────────────────────────────────────
with tab3:
    st.markdown("""
    <div class="section-header">Price Chart with Trade Signals <span class="tag">Per Agent</span></div>
    <div class="section-desc">See exactly where the agent entered and exited positions overlaid on the real stock price.</div>
    """, unsafe_allow_html=True)

    selected_ticker = st.selectbox("Select Agent / Ticker", selected_tickers)
    res = results.get(selected_ticker)

    if res:
        trades = pd.DataFrame(res.get("trades", []))
        if not trades.empty:
            st.markdown("""
            <div class="insight-box">
                <div class="insight-title">📖 Reading the 3-panel chart</div>
                <strong>Panel 1 — Price + Signals:</strong> The stock's price history.
                Green ▲ triangles = BUY signals (agent bought here).
                Red ▼ triangles = SELL signals (agent sold here).
                Ideally buys cluster near troughs and sells near peaks.<br><br>
                <strong>Panel 2 — Portfolio Value:</strong> The agent's total capital (cash + stock position value) at each step.
                Rising = the agent is making money. The shaded area shows magnitude.<br><br>
                <strong>Panel 3 — Reward:</strong> The RL reward signal the agent received at each step.
                Green bars = positive reward (profitable action), red bars = penalty (bad action).
                This is what the neural network was trained to maximise.
            </div>
            """, unsafe_allow_html=True)

            fig3 = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                row_heights=[0.50, 0.28, 0.22],
                vertical_spacing=0.035,
                subplot_titles=["Price + Trade Signals", "Portfolio Value (₹)", "Step Reward"],
            )

            # Price
            fig3.add_trace(go.Scatter(
                x=trades["step"], y=trades["price"],
                name="Price", line=dict(color="rgba(200,210,255,0.8)", width=1.5),
                hovertemplate="Price: ₹%{y:.2f}<extra></extra>",
            ), row=1, col=1)

            if show_signals:
                buys  = trades[trades["action"] == "BUY"]
                sells = trades[trades["action"] == "SELL"]
                fig3.add_trace(go.Scatter(
                    x=buys["step"], y=buys["price"], mode="markers", name="BUY",
                    marker=dict(symbol="triangle-up", color="#00ff96", size=11,
                                line=dict(width=1.5, color="#004422")),
                    hovertemplate="BUY @ ₹%{y:.2f} (step %{x})<extra></extra>",
                ), row=1, col=1)
                fig3.add_trace(go.Scatter(
                    x=sells["step"], y=sells["price"], mode="markers", name="SELL",
                    marker=dict(symbol="triangle-down", color="#ff4466", size=11,
                                line=dict(width=1.5, color="#440011")),
                    hovertemplate="SELL @ ₹%{y:.2f} (step %{x})<extra></extra>",
                ), row=1, col=1)

            # Portfolio value
            fig3.add_trace(go.Scatter(
                x=trades["step"], y=trades["portfolio_value"],
                name="Portfolio Value",
                fill="tozeroy", fillcolor="rgba(0,255,150,0.07)",
                line=dict(color="#00ff96", width=2),
                hovertemplate="Portfolio: ₹%{y:,.0f}<extra></extra>",
            ), row=2, col=1)

            # Reward
            reward_colors = ["#00ff96" if r >= 0 else "#ff4466" for r in trades["reward"]]
            fig3.add_trace(go.Bar(
                x=trades["step"], y=trades["reward"],
                name="Reward", marker_color=reward_colors,
                hovertemplate="Reward: %{y:.4f}<extra></extra>",
            ), row=3, col=1)

            fig3.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                height=660,
                showlegend=True,
                hovermode="x unified",
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No trade data found for this ticker.")
    else:
        st.info("No result data found for the selected ticker.")

# ─── Tab 4: Trade Log ─────────────────────────────────────────────────────
with tab4:
    st.markdown("""
    <div class="section-header">Trade Signal Log <span class="tag">Raw Data</span></div>
    <div class="section-desc">Every trade action the agents took, with timestamp, price, and direction. Green rows = BUY, Red rows = SELL.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        <div class="insight-title">📖 Column guide</div>
        <strong>step</strong> — Trading day index within the test period.
        <strong>action</strong> — What the agent decided: BUY (go long), SELL (close/go short), HOLD (do nothing).
        <strong>price</strong> — Stock price at the moment of the decision.
        <strong>portfolio_value</strong> — Agent's total net worth immediately after the action.
        <strong>reward</strong> — The reinforcement learning signal received (how "good" the model judged this action to be).
    </div>
    """, unsafe_allow_html=True)

    if not signals_df.empty:
        filtered = signals_df[signals_df["ticker"].isin(selected_tickers)] \
                   if "ticker" in signals_df.columns else signals_df

        def color_action(val):
            if val == "BUY":  return "background-color: rgba(0,255,150,0.1); color: #00ff96"
            if val == "SELL": return "background-color: rgba(255,68,102,0.1); color: #ff4466"
            return "color: rgba(255,255,255,0.4)"

        if not filtered.empty:
            st.dataframe(
                filtered.style.applymap(color_action, subset=["action"]),
                use_container_width=True, height=400,
            )
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Total Signals", len(filtered))
            if "action" in filtered.columns:
                with col_b:
                    st.metric("BUY Signals", (filtered["action"] == "BUY").sum())
                with col_c:
                    st.metric("SELL Signals", (filtered["action"] == "SELL").sum())
        else:
            st.info("No trade signals for selected tickers.")
    else:
        st.info("No trade signals found. Run training first.")

# ─── Tab 5: Risk Analysis ──────────────────────────────────────────────────
with tab5:
    # Drawdown
    st.markdown("""
    <div class="section-header">Drawdown Over Time <span class="tag">Risk</span></div>
    <div class="section-desc">Shows how far each agent's portfolio fell from its previous peak at every point in the test period.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        <div class="insight-title">📖 What is drawdown?</div>
        Drawdown measures how much value was lost from a portfolio's highest point to its lowest before recovery.
        A drawdown of <strong>-15%</strong> means the portfolio fell 15% from its peak.
        <strong>Deep, prolonged drawdowns</strong> are bad — they represent extended losing periods the agent couldn't escape.
        Ideal agents show <strong>shallow, short</strong> drawdowns that recover quickly.
    </div>
    """, unsafe_allow_html=True)

    fig5 = go.Figure()
    for i, ticker in enumerate(selected_tickers):
        res = results.get(ticker)
        if not res:
            continue
        pv = np.array(res.get("portfolio_history", []))
        if len(pv) < 2:
            continue
        peak = np.maximum.accumulate(pv)
        dd   = (peak - pv) / (peak + 1e-9) * 100
        r, g, b = [int(x * 255) for x in px.colors.hex_to_rgb(COLORS[i % len(COLORS)])]
        fig5.add_trace(go.Scatter(
            y=-dd, name=ticker,
            fill="tozeroy",
            fillcolor=f"rgba({r},{g},{b},0.12)",
            line=dict(color=COLORS[i % len(COLORS)], width=2),
            hovertemplate=f"<b>{ticker}</b><br>Day %{{x}}<br>Drawdown: %{{y:.2f}}%<extra></extra>",
        ))

    fig5.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        height=340,
        xaxis_title="Trading Day",
        yaxis_title="Drawdown (%)",
        hovermode="x unified",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.divider()

    # Return distribution
    st.markdown("""
    <div class="section-header">Return Distribution <span class="tag">Statistics</span></div>
    <div class="section-desc">Histogram of daily percentage returns — shows whether gains/losses are symmetric and how fat the tails are.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        <div class="insight-title">📖 Reading the histogram</div>
        Each bar represents how frequently the portfolio returned a given percentage in a single day.
        A good distribution is <strong>centred above 0%</strong> (more positive days than negative),
        with a tall peak (consistent returns) and <strong>thin tails</strong> (few extreme losses).
        A wide, flat distribution means high volatility — unpredictable daily swings.
    </div>
    """, unsafe_allow_html=True)

    fig6 = go.Figure()
    for i, ticker in enumerate(selected_tickers):
        res = results.get(ticker)
        if not res:
            continue
        pv   = np.array(res.get("portfolio_history", []))
        rets = np.diff(pv) / (pv[:-1] + 1e-9) * 100
        fig6.add_trace(go.Histogram(
            x=rets, name=ticker, opacity=0.65, nbinsx=50,
            marker_color=COLORS[i % len(COLORS)],
            hovertemplate=f"<b>{ticker}</b><br>Return: %{{x:.2f}}%<br>Count: %{{y}}<extra></extra>",
        ))

    fig6.add_vline(x=0, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                   annotation_text="Zero", annotation_font=dict(size=10, color="rgba(255,255,255,0.4)"))

    fig6.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        height=300,
        barmode="overlay",
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig6, use_container_width=True)

    st.divider()

    # Sharpe / Calmar
    st.markdown("""
    <div class="section-header">Risk-Adjusted Ratios <span class="tag">Comparison</span></div>
    <div class="section-desc">Comparing Sharpe and Calmar ratios across agents — both reward return while penalising risk.</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
        <div class="insight-title">📖 Sharpe vs Calmar</div>
        <strong>Sharpe Ratio</strong> = average return ÷ standard deviation of returns.
        It measures consistency — are the returns smooth or all over the place?<br>
        <strong>Calmar Ratio</strong> = annual return ÷ max drawdown.
        It rewards making money without catastrophic losses.<br><br>
        Both ratios: <span class="good">&gt;1 good · &gt;2 great · &lt;0 losing money</span>.
        A high Sharpe but low Calmar suggests an agent that's consistent but had one big crash.
    </div>
    """, unsafe_allow_html=True)

    comp_data = []
    for ticker in selected_tickers:
        res = results.get(ticker)
        if not res:
            continue
        m = res.get("metrics", {})
        comp_data.append({
            "ticker": ticker,
            "sharpe": m.get("sharpe_ratio", 0),
            "calmar": m.get("calmar_ratio", 0),
            "max_dd": m.get("max_drawdown_pct", 0),
        })

    if comp_data:
        df_comp = pd.DataFrame(comp_data)
        fig7 = go.Figure()
        fig7.add_trace(go.Bar(
            x=df_comp["ticker"], y=df_comp["sharpe"], name="Sharpe Ratio",
            marker_color="#00d4ff",
            hovertemplate="<b>%{x}</b><br>Sharpe: %{y:.3f}<extra></extra>",
        ))
        fig7.add_trace(go.Bar(
            x=df_comp["ticker"], y=df_comp["calmar"], name="Calmar Ratio",
            marker_color="#ffe066",
            hovertemplate="<b>%{x}</b><br>Calmar: %{y:.3f}<extra></extra>",
        ))
        fig7.add_hline(y=1, line_dash="dot", line_color="rgba(255,255,255,0.25)",
                       annotation_text="Target ≥ 1",
                       annotation_font=dict(size=10, color="rgba(255,255,255,0.35)"))
        fig7.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            height=320,
            barmode="group",
            yaxis_title="Ratio Value",
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig7, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div class="footer">
    MULTI-AGENT TRADING ECOSYSTEM &nbsp;·&nbsp; RL-BASED AUTOMATED TRADING
    &nbsp;·&nbsp; PPO &amp; DQN &nbsp;·&nbsp; ANNA UNIVERSITY PROJECT 2025–26
</div>
""", unsafe_allow_html=True)