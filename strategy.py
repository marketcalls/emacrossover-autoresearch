"""
EMA Crossover Strategy - The file the agent modifies.

This is the ONLY file the agent edits. Everything is fair game:
- EMA periods, additional indicators, filters
- Entry/exit conditions, position sizing
- Stop loss, trailing stop, take profit logic
- Trend filters, volatility filters, volume filters
- Any TA-Lib indicator combination

The function signature must remain: generate_signals(df) -> (entries, exits, allocation)

Available columns in df: open, high, low, close, volume
Available libraries: talib (as tl), pandas, numpy, openalgo.ta (for exrem)
"""

import numpy as np
import pandas as pd
import talib as tl
from openalgo import ta

# ---------------------------------------------------------------------------
# Strategy Parameters (tune these)
# ---------------------------------------------------------------------------

FAST_EMA = 10
SLOW_EMA = 30
ALLOCATION = 0.75           # fraction of capital per trade


# ---------------------------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------------------------

def generate_signals(df):
    """
    Generate entry and exit signals from OHLCV data.

    Args:
        df: DataFrame with columns [open, high, low, close, volume] and DatetimeIndex

    Returns:
        entries: boolean pd.Series (True = buy signal)
        exits: boolean pd.Series (True = sell signal)
        allocation: float between 0 and 1 (fraction of capital per trade)
    """
    close = df["close"]

    # EMA Crossover
    ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
    ema_slow = pd.Series(tl.EMA(close.values, timeperiod=SLOW_EMA), index=close.index)

    # Raw crossover signals
    buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

    # Clean signals with exrem (remove duplicate consecutive signals)
    entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
    exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

    # Ensure output is boolean pd.Series
    if not isinstance(entries, pd.Series):
        entries = pd.Series(entries, index=close.index)
    if not isinstance(exits, pd.Series):
        exits = pd.Series(exits, index=close.index)
    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits, ALLOCATION
