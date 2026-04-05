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

FAST_EMA = 12
ENTRY_SLOW_EMA = 30
EXIT_SLOW_EMA = 50
MOMENTUM_LOOKBACK = 9     # EMA momentum lookback
ALLOCATION = 0.75


# ---------------------------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------------------------

def generate_signals(df):
    close = df["close"]

    ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
    ema_entry = pd.Series(tl.EMA(close.values, timeperiod=ENTRY_SLOW_EMA), index=close.index)
    ema_exit = pd.Series(tl.EMA(close.values, timeperiod=EXIT_SLOW_EMA), index=close.index)

    # Entry: EMA 10 crosses above EMA 30
    buy_raw = (ema_fast > ema_entry) & (ema_fast.shift(1) <= ema_entry.shift(1))

    # Exit 1: EMA 10 crosses below EMA 50 (standard asymmetric)
    ema_cross_exit = (ema_fast < ema_exit) & (ema_fast.shift(1) >= ema_exit.shift(1))

    # Exit 2: EMA 10 momentum has been declining for MOMENTUM_LOOKBACK days
    # AND close is below EMA 10 (confirming weakness)
    ema_change = ema_fast - ema_fast.shift(1)
    declining = ema_change.rolling(window=MOMENTUM_LOOKBACK).max() < 0
    momentum_exit = declining & (close < ema_fast)

    sell_raw = ema_cross_exit | momentum_exit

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
