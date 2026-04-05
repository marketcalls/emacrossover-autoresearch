"""
EMA Crossover Strategy - The file the agent modifies.
"""

import numpy as np
import pandas as pd
import talib as tl
from openalgo import ta

# ---------------------------------------------------------------------------
# Strategy Parameters
# ---------------------------------------------------------------------------

FAST_EMA = 10
ENTRY_SLOW_EMA = 30     # for entry signal
EXIT_SLOW_EMA = 50      # for exit signal (hold longer)
ALLOCATION = 0.80


# ---------------------------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------------------------

def generate_signals(df):
    close = df["close"]

    # Three EMAs
    ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
    ema_entry = pd.Series(tl.EMA(close.values, timeperiod=ENTRY_SLOW_EMA), index=close.index)
    ema_exit = pd.Series(tl.EMA(close.values, timeperiod=EXIT_SLOW_EMA), index=close.index)

    # Entry: fast crosses above entry EMA (quick entry)
    buy_raw = (ema_fast > ema_entry) & (ema_fast.shift(1) <= ema_entry.shift(1))

    # Exit: fast crosses below exit EMA (slow exit, hold winners longer)
    sell_raw = (ema_fast < ema_exit) & (ema_fast.shift(1) >= ema_exit.shift(1))

    # Clean signals
    entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
    exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

    if not isinstance(entries, pd.Series):
        entries = pd.Series(entries, index=close.index)
    if not isinstance(exits, pd.Series):
        exits = pd.Series(exits, index=close.index)
    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits, ALLOCATION
