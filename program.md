# EMA Crossover Autoresearch

This is an experiment to have the LLM autonomously improve a trading strategy.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed data loading, backtest execution, evaluation harness, scoring. Do not modify.
   - `strategy.py` — the file you modify. Indicators, entry/exit logic, filters, parameters.
4. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs a full 10-year backtest of SBIN (NSE) on daily data. You launch it simply as: `source ../../venv/bin/activate && python prepare.py`

**What you CAN do:**
- Modify `strategy.py` — this is the only file you edit. Everything is fair game: EMA periods, additional indicators (RSI, MACD, ADX, ATR, Bollinger Bands, etc.), trend filters, volatility filters, volume filters, entry/exit conditions, allocation percentage, trailing stops, multi-condition logic.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation harness, data loading, fee model, and scoring function.
- Change the symbol (SBIN), exchange (NSE), interval (Daily), or lookback period (10 years).
- Change fees (0.111% + Rs 20) or initial capital (Rs 10,00,000).
- Install new packages. You can only use what's already installed: talib, pandas, numpy, openalgo, vectorbt.

**The goal: achieve ALL THREE targets simultaneously:**
- Total Return >= 250%
- Sharpe Ratio >= 1.2
- Max Drawdown <= 18%

**Current baseline (EMA 10/30 crossover):**
- Total Return: 171.99%
- Sharpe Ratio: 0.81
- Max Drawdown: 24.23%

The composite `score` (lower is better) combines distance from all three targets. Score = 0.0 means all targets met.

**Constraints:**
- The strategy must use at least one EMA crossover as its core signal (this is an EMA crossover autoresearch, not a free-for-all).
- Minimum 15 trades over 10 years for statistical reliability.
- The `generate_signals(df)` function signature must not change.

**Ideas to explore (in rough priority order):**
1. Tune EMA periods (try 5/20, 8/21, 12/26, 9/30, 15/50, etc.)
2. Add trend filter (e.g., only buy when close > SMA 200, or ADX > 25)
3. Add volatility filter (e.g., skip trades when ATR is too high)
4. Add drawdown control (e.g., exit when RSI > 80, or trailing stop via ATR)
5. Adjust allocation (try 0.5 to 0.95)
6. Add volume confirmation (e.g., volume > SMA of volume)
7. Combine EMA crossover with RSI filter (e.g., only buy when RSI < 60)
8. Use MACD histogram as confirmation
9. Try different exit strategies (ATR trailing stop, time-based exit, etc.)
10. Multi-condition entries (EMA cross + RSI + ADX all confirming)

## Output format

Once the script finishes it prints a summary like this:

```
--- Metrics ---
total_return:   171.99%
sharpe:         0.8092
sortino:        1.2264
max_drawdown:   24.23%
win_rate:       50.0%
total_trades:   38
profit_factor:  2.90

--- Targets ---
Total Return >= 250%:  171.99%  [NOT MET]
Sharpe >= 1.2:         0.8092   [NOT MET]
Max DD <= 18%:         24.23%   [NOT MET]

--- Summary ---
score:          0.XXXXXX
all_targets:    NO
```

You can extract the key metrics from the log file:

```
grep "^score:\|^total_return:\|^sharpe:\|^max_drawdown:\|^all_targets:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 8 columns:

```
commit	score	total_return	sharpe	max_drawdown	total_trades	status	description
```

1. git commit hash (short, 7 chars)
2. composite score (lower is better, e.g. 0.123456) — use 999.999999 for crashes
3. total_return % (e.g. 171.99)
4. sharpe ratio (e.g. 0.8092)
5. max_drawdown % (e.g. 24.23)
6. total_trades (e.g. 38)
7. status: `keep`, `discard`, or `crash`
8. short text description of what this experiment tried

Example:

```
commit	score	total_return	sharpe	max_drawdown	total_trades	status	description
a1b2c3d	0.654321	171.99	0.8092	24.23	38	keep	baseline EMA 10/30
b2c3d4e	0.543210	195.50	0.9100	22.10	35	keep	EMA 8/21 with SMA 200 filter
c3d4e5f	0.789000	120.00	0.6500	15.00	12	discard	EMA 5/15 too few trades
d4e5f6g	999.999999	0.00	0.0000	0.00	0	crash	broken RSI filter
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/apr5`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `strategy.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `source ../../venv/bin/activate && python prepare.py > run.log 2>&1`
5. Read out the results: `grep "^score:\|^total_return:\|^sharpe:\|^max_drawdown:\|^total_trades:\|^all_targets:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up on that idea.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If score improved (lower), you "advance" the branch, keeping the git commit
9. If score is equal or worse, you git reset back to where you started
10. If all_targets = YES, congratulations! Log it and keep going to see if you can improve further.

The idea is that you are a completely autonomous quant researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate.

**Crashes**: If a run crashes (e.g. a bug in strategy.py), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the strategy file for new angles, try combining previous near-misses, try more radical filter combinations. The loop runs until the human interrupts you, period.

**IMPORTANT RULES:**
- Always use TA-Lib (`talib as tl`) for indicators. Never use VectorBT built-in indicators.
- Always clean signals with `ta.exrem()` after `.fillna(False)`.
- Never modify `prepare.py`.
- The function signature `generate_signals(df) -> (entries, exits, allocation)` is sacred.
- Keep strategy.py readable. Avoid unnecessary complexity for marginal gains.
