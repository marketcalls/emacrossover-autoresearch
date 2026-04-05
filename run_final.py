"""
Final strategy runner - generates equity curve, trades CSV, and QuantStats tearsheet.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import talib as tl
import vectorbt as vbt
from dotenv import find_dotenv, load_dotenv
from openalgo import api, ta

# --- Config ---
script_dir = Path(__file__).resolve().parent
load_dotenv(find_dotenv(), override=False)

SYMBOL = "SBIN"
EXCHANGE = "NSE"
INTERVAL = "D"
INIT_CASH = 1_000_000
FEES = 0.00111
FIXED_FEES = 20
BENCHMARK_SYMBOL = "NIFTY"
BENCHMARK_EXCHANGE = "NSE_INDEX"

# --- Strategy Parameters (winning combo) ---
FAST_EMA = 12
ENTRY_SLOW_EMA = 30
EXIT_SLOW_EMA = 50
MOMENTUM_LOOKBACK = 9
ALLOCATION = 0.73

# --- Fetch Data ---
client = api(
    api_key=os.getenv("OPENALGO_API_KEY"),
    host=os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"),
)

end_date = datetime.now().date()
start_date = end_date - timedelta(days=365 * 10)

print(f"Fetching {SYMBOL} ({EXCHANGE}) {INTERVAL} data from {start_date} to {end_date}")

df = client.history(
    symbol=SYMBOL, exchange=EXCHANGE, interval=INTERVAL,
    start_date=start_date.strftime("%Y-%m-%d"),
    end_date=end_date.strftime("%Y-%m-%d"),
    source="db",
)

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
else:
    df.index = pd.to_datetime(df.index)
df = df.sort_index()
if df.index.tz is not None:
    df.index = df.index.tz_convert(None)

close = df["close"]
print(f"Data loaded: {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

# --- Strategy Signals ---
ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
ema_entry = pd.Series(tl.EMA(close.values, timeperiod=ENTRY_SLOW_EMA), index=close.index)
ema_exit = pd.Series(tl.EMA(close.values, timeperiod=EXIT_SLOW_EMA), index=close.index)

buy_raw = (ema_fast > ema_entry) & (ema_fast.shift(1) <= ema_entry.shift(1))

ema_cross_exit = (ema_fast < ema_exit) & (ema_fast.shift(1) >= ema_exit.shift(1))
ema_change = ema_fast - ema_fast.shift(1)
declining = ema_change.rolling(window=MOMENTUM_LOOKBACK).max() < 0
momentum_exit = declining & (close < ema_fast)
sell_raw = ema_cross_exit | momentum_exit

entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

if not isinstance(entries, pd.Series):
    entries = pd.Series(entries, index=close.index)
if not isinstance(exits, pd.Series):
    exits = pd.Series(exits, index=close.index)
entries = entries.astype(bool)
exits = exits.astype(bool)

print(f"Signals - Entries: {entries.sum()}, Exits: {exits.sum()}")

# --- Backtest ---
pf = vbt.Portfolio.from_signals(
    close, entries, exits,
    init_cash=INIT_CASH,
    size=ALLOCATION,
    size_type="percent",
    fees=FEES,
    fixed_fees=FIXED_FEES,
    direction="longonly",
    min_size=1,
    size_granularity=1,
    freq="1D",
)

# --- Benchmark ---
print(f"\nFetching benchmark: {BENCHMARK_SYMBOL} ({BENCHMARK_EXCHANGE})")
df_bench = client.history(
    symbol=BENCHMARK_SYMBOL, exchange=BENCHMARK_EXCHANGE, interval=INTERVAL,
    start_date=start_date.strftime("%Y-%m-%d"),
    end_date=end_date.strftime("%Y-%m-%d"),
    source="db",
)
if "timestamp" in df_bench.columns:
    df_bench["timestamp"] = pd.to_datetime(df_bench["timestamp"])
    df_bench = df_bench.set_index("timestamp")
else:
    df_bench.index = pd.to_datetime(df_bench.index)
df_bench = df_bench.sort_index()
if df_bench.index.tz is not None:
    df_bench.index = df_bench.index.tz_convert(None)

bench_close = df_bench["close"].reindex(close.index).ffill().bfill()
pf_bench = vbt.Portfolio.from_holding(bench_close, init_cash=INIT_CASH, fees=FEES, freq="1D")

# --- Results ---
print("\n" + "=" * 60)
print(f"  Asymmetric EMA {FAST_EMA}/{ENTRY_SLOW_EMA}/{EXIT_SLOW_EMA} + Momentum Exit")
print(f"  {SYMBOL} ({EXCHANGE}) | 10 Years | Allocation {ALLOCATION}")
print("=" * 60)
print(pf.stats())

print("\n--- Strategy vs Benchmark ---")
comparison = pd.DataFrame({
    "Strategy": [
        f"{pf.total_return() * 100:.2f}%",
        f"{pf.sharpe_ratio():.2f}",
        f"{pf.sortino_ratio():.2f}",
        f"{abs(pf.max_drawdown()) * 100:.2f}%",
        f"{pf.trades.win_rate() * 100:.1f}%",
        f"{pf.trades.count()}",
        f"{pf.trades.profit_factor():.2f}",
    ],
    f"Benchmark ({BENCHMARK_SYMBOL})": [
        f"{pf_bench.total_return() * 100:.2f}%",
        f"{pf_bench.sharpe_ratio():.2f}",
        f"{pf_bench.sortino_ratio():.2f}",
        f"{abs(pf_bench.max_drawdown()) * 100:.2f}%",
        "-",
        "-",
        "-",
    ],
}, index=["Total Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown",
          "Win Rate", "Total Trades", "Profit Factor"])
print(comparison.to_string())

# --- Equity Curve Plot ---
print("\nGenerating equity curve...")
fig = pf.plot(
    subplots=["value", "underwater", "cum_returns"],
    template="plotly_dark",
    title=f"Asymmetric EMA {FAST_EMA}/{ENTRY_SLOW_EMA}/{EXIT_SLOW_EMA} + Momentum Exit - {SYMBOL} ({EXCHANGE})",
)
fig.show()

# --- Export Trades ---
trades_file = script_dir / f"{SYMBOL}_final_trades.csv"
pf.positions.records_readable.to_csv(trades_file, index=False)
print(f"Trades exported to {trades_file}")

# --- QuantStats Tearsheet ---
try:
    import quantstats as qs

    strategy_returns = pf.returns()
    if strategy_returns.index.tz is not None:
        strategy_returns.index = strategy_returns.index.tz_convert(None)

    tearsheet_file = script_dir / f"{SYMBOL}_final_tearsheet.html"
    qs.reports.html(
        strategy_returns,
        benchmark="^NSEI",
        output=str(tearsheet_file),
        title=f"{SYMBOL} - Asymmetric EMA {FAST_EMA}/{ENTRY_SLOW_EMA}/{EXIT_SLOW_EMA} + Momentum Exit",
    )
    print(f"\nQuantStats tearsheet saved to {tearsheet_file}")

except ImportError:
    print("\nQuantStats not installed. Run: pip install quantstats")
