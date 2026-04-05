"""
Fixed evaluation harness for EMA Crossover autoresearch.
DO NOT MODIFY. This file contains data loading, backtest execution, and metric evaluation.

Usage:
    python prepare.py               # run strategy.py and evaluate
    python prepare.py --baseline    # record baseline metrics

The agent modifies strategy.py. This file is read-only.
"""

import os
import sys
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import talib as tl
import vectorbt as vbt
from dotenv import find_dotenv, load_dotenv
from openalgo import api, ta

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

SYMBOL = "SBIN"
EXCHANGE = "NSE"
INTERVAL = "D"
LOOKBACK_YEARS = 10
INIT_CASH = 1_000_000
FEES = 0.00111              # 0.111% per side (Indian delivery: STT + statutory)
FIXED_FEES = 20             # Rs 20 per order
BENCHMARK_SYMBOL = "NIFTY"
BENCHMARK_EXCHANGE = "NSE_INDEX"

# Target goals
TARGET_TOTAL_RETURN = 250.0     # %
TARGET_SHARPE = 1.2
TARGET_MAX_DRAWDOWN = 18.0      # % (lower is better)

# ---------------------------------------------------------------------------
# Data Loading (fixed)
# ---------------------------------------------------------------------------

script_dir = Path(__file__).resolve().parent
load_dotenv(find_dotenv(), override=False)


def load_data():
    """Load SBIN and NIFTY data from DuckDB. Returns (df, df_bench)."""
    client = api(
        api_key=os.getenv("OPENALGO_API_KEY"),
        host=os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"),
    )

    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=365 * LOOKBACK_YEARS)

    # Fetch SBIN
    df = client.history(
        symbol=SYMBOL, exchange=EXCHANGE, interval=INTERVAL,
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        source="db",
    )
    df = _normalize_df(df)

    # Fetch NIFTY benchmark
    df_bench = client.history(
        symbol=BENCHMARK_SYMBOL, exchange=BENCHMARK_EXCHANGE, interval=INTERVAL,
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        source="db",
    )
    df_bench = _normalize_df(df_bench)

    return df, df_bench


def _normalize_df(df):
    """Normalize DataFrame index to tz-naive DatetimeIndex."""
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    else:
        df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    return df


# ---------------------------------------------------------------------------
# Backtest Execution (fixed)
# ---------------------------------------------------------------------------

def run_backtest(df, df_bench):
    """
    Import strategy.py, generate signals, run backtest, return metrics dict.
    This is the fixed evaluation function. The agent cannot modify this.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Import strategy module (the file the agent modifies)
    import importlib
    if "strategy" in sys.modules:
        del sys.modules["strategy"]
    sys.path.insert(0, str(script_dir))
    import strategy

    # Get signals from strategy
    entries, exits, allocation = strategy.generate_signals(df)

    # Validate and coerce signals
    if not isinstance(entries, pd.Series):
        entries = pd.Series(entries, index=close.index)
    if not isinstance(exits, pd.Series):
        exits = pd.Series(exits, index=close.index)
    entries = entries.astype(bool)
    exits = exits.astype(bool)
    assert 0.0 < allocation <= 1.0, "allocation must be between 0 and 1"

    n_entries = entries.sum()
    n_exits = exits.sum()

    if n_entries < 5:
        print(f"WARNING: Only {n_entries} entry signals. Strategy may be too restrictive.")

    # Run backtest (fixed parameters - agent cannot change fees or init_cash)
    pf = vbt.Portfolio.from_signals(
        close, entries, exits,
        init_cash=INIT_CASH,
        size=allocation,
        size_type="percent",
        fees=FEES,
        fixed_fees=FIXED_FEES,
        direction="longonly",
        min_size=1,
        size_granularity=1,
        freq="1D",
    )

    # Benchmark
    bench_close = df_bench["close"].reindex(close.index).ffill().bfill()
    pf_bench = vbt.Portfolio.from_holding(bench_close, init_cash=INIT_CASH, fees=FEES, freq="1D")

    # Extract metrics
    total_return = pf.total_return() * 100
    sharpe = pf.sharpe_ratio()
    sortino = pf.sortino_ratio()
    max_dd = abs(pf.max_drawdown()) * 100
    win_rate = pf.trades.win_rate() * 100
    total_trades = pf.trades.count()
    profit_factor = pf.trades.profit_factor()
    bench_return = pf_bench.total_return() * 100

    # Handle NaN/Inf
    sharpe = 0.0 if (math.isnan(sharpe) or math.isinf(sharpe)) else sharpe
    sortino = 0.0 if (math.isnan(sortino) or math.isinf(sortino)) else sortino
    profit_factor = 0.0 if (math.isnan(profit_factor) or math.isinf(profit_factor)) else profit_factor

    metrics = {
        "total_return": round(total_return, 2),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 2),
        "win_rate": round(win_rate, 1),
        "total_trades": int(total_trades),
        "profit_factor": round(profit_factor, 2),
        "bench_return": round(bench_return, 2),
        "entries": int(n_entries),
        "exits": int(n_exits),
    }

    return metrics


# ---------------------------------------------------------------------------
# Composite Score (lower is better, like val_bpb)
# ---------------------------------------------------------------------------

def compute_score(metrics):
    """
    Composite score: lower is better (like val_bpb in autoresearch).

    Penalizes distance from targets:
    - Total Return: want >= 250% (higher is better)
    - Sharpe: want >= 1.2 (higher is better)
    - Max Drawdown: want <= 18% (lower is better)

    Score = 0.0 means all targets met perfectly.
    Each component is normalized so they contribute roughly equally.
    """
    # Distance from targets (0 = met, positive = not met)
    return_gap = max(0, TARGET_TOTAL_RETURN - metrics["total_return"]) / TARGET_TOTAL_RETURN
    sharpe_gap = max(0, TARGET_SHARPE - metrics["sharpe"]) / TARGET_SHARPE
    dd_gap = max(0, metrics["max_drawdown"] - TARGET_MAX_DRAWDOWN) / TARGET_MAX_DRAWDOWN

    # Bonus for exceeding targets (negative contribution)
    return_bonus = max(0, metrics["total_return"] - TARGET_TOTAL_RETURN) / TARGET_TOTAL_RETURN * 0.1
    sharpe_bonus = max(0, metrics["sharpe"] - TARGET_SHARPE) / TARGET_SHARPE * 0.1

    # Penalty for too few trades (unreliable results)
    trade_penalty = 0.2 if metrics["total_trades"] < 15 else 0.0

    score = return_gap + sharpe_gap + dd_gap - return_bonus - sharpe_bonus + trade_penalty
    return round(score, 6)


def targets_met(metrics):
    """Check if all three targets are met."""
    return (
        metrics["total_return"] >= TARGET_TOTAL_RETURN
        and metrics["sharpe"] >= TARGET_SHARPE
        and metrics["max_drawdown"] <= TARGET_MAX_DRAWDOWN
    )


# ---------------------------------------------------------------------------
# Output (fixed format - agent reads this with grep)
# ---------------------------------------------------------------------------

def print_results(metrics, score):
    """Print results in parseable format (like autoresearch train.py output)."""
    print("\n" + "=" * 60)
    print(f"  EMA Crossover Autoresearch - {SYMBOL} ({EXCHANGE})")
    print("=" * 60)

    print(f"\n--- Metrics ---")
    print(f"total_return:   {metrics['total_return']:.2f}%")
    print(f"sharpe:         {metrics['sharpe']:.4f}")
    print(f"sortino:        {metrics['sortino']:.4f}")
    print(f"max_drawdown:   {metrics['max_drawdown']:.2f}%")
    print(f"win_rate:       {metrics['win_rate']:.1f}%")
    print(f"total_trades:   {metrics['total_trades']}")
    print(f"profit_factor:  {metrics['profit_factor']:.2f}")
    print(f"bench_return:   {metrics['bench_return']:.2f}%")
    print(f"entries:        {metrics['entries']}")
    print(f"exits:          {metrics['exits']}")

    print(f"\n--- Targets ---")
    tr_status = "MET" if metrics["total_return"] >= TARGET_TOTAL_RETURN else "NOT MET"
    sh_status = "MET" if metrics["sharpe"] >= TARGET_SHARPE else "NOT MET"
    dd_status = "MET" if metrics["max_drawdown"] <= TARGET_MAX_DRAWDOWN else "NOT MET"
    print(f"Total Return >= {TARGET_TOTAL_RETURN}%:  {metrics['total_return']:.2f}%  [{tr_status}]")
    print(f"Sharpe >= {TARGET_SHARPE}:            {metrics['sharpe']:.4f}  [{sh_status}]")
    print(f"Max DD <= {TARGET_MAX_DRAWDOWN}%:          {metrics['max_drawdown']:.2f}%  [{dd_status}]")

    all_met = targets_met(metrics)
    print(f"\n--- Summary ---")
    print(f"score:          {score:.6f}")
    print(f"all_targets:    {'YES' if all_met else 'NO'}")

    if all_met:
        print("\n*** ALL TARGETS MET! ***")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Loading {SYMBOL} ({EXCHANGE}) {INTERVAL} data ({LOOKBACK_YEARS} years)...")
    df, df_bench = load_data()
    print(f"Data loaded: {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

    print(f"\nRunning strategy...")
    try:
        metrics = run_backtest(df, df_bench)
        score = compute_score(metrics)
        print_results(metrics, score)
    except Exception as e:
        print(f"\nCRASH: {e}")
        import traceback
        traceback.print_exc()
        print("\n--- Summary ---")
        print(f"score:          999.999999")
        print(f"all_targets:    NO")
        sys.exit(1)
