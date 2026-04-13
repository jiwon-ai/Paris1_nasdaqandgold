import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ─────────────────────────────────────────────
START  = "2022-01-01"
END    = "2025-12-31"
IS_END = "2023-12-31"

# ── 1. Data Collection ────────────────────────────────────────
print("1. Downloading market data...")
nq  = yf.download("NQ=F", start=START, end=END, interval="1d")
gc  = yf.download("GC=F", start=START, end=END, interval="1d")
vix = yf.download("^VIX", start=START, end=END, interval="1d")
nq.to_csv("data/nq_daily.csv")
gc.to_csv("data/gc_daily.csv")
vix.to_csv("data/vix_daily.csv")
print(f"   NQ:{len(nq)} rows | GC:{len(gc)} rows | VIX:{len(vix)} rows")

# ── 2. Macro Event Calendar ───────────────────────────────────
macro_dates = pd.to_datetime([
    # FOMC
    "2022-01-26","2022-03-16","2022-05-04","2022-06-15",
    "2022-07-27","2022-09-21","2022-11-02","2022-12-14",
    "2023-02-01","2023-03-22","2023-05-03","2023-06-14",
    "2023-07-26","2023-09-20","2023-11-01","2023-12-13",
    "2024-01-31","2024-03-20","2024-05-01","2024-06-12",
    "2024-07-31","2024-09-18","2024-11-07","2024-12-18",
    "2025-01-29","2025-03-19","2025-05-07","2025-06-11",
    "2025-07-30","2025-09-17","2025-11-05","2025-12-10",
    # CPI
    "2022-01-12","2022-02-10","2022-03-10","2022-04-12",
    "2022-05-11","2022-06-10","2022-07-13","2022-08-10",
    "2022-09-13","2022-10-13","2022-11-10","2022-12-13",
    "2023-01-12","2023-02-14","2023-03-14","2023-04-12",
    "2023-05-10","2023-06-13","2023-07-12","2023-08-10",
    "2023-09-13","2023-10-12","2023-11-14","2023-12-12",
    "2024-01-11","2024-02-13","2024-03-12","2024-04-10",
    "2024-05-15","2024-06-12","2024-07-11","2024-08-14",
    "2024-09-11","2024-10-10","2024-11-13","2024-12-11",
    "2025-01-15","2025-02-12","2025-03-12","2025-04-10",
    # NFP
    "2022-01-07","2022-02-04","2022-03-04","2022-04-01",
    "2022-05-06","2022-06-03","2022-07-08","2022-08-05",
    "2022-09-02","2022-10-07","2022-11-04","2022-12-02",
    "2023-01-06","2023-02-03","2023-03-10","2023-04-07",
    "2023-05-05","2023-06-02","2023-07-07","2023-08-04",
    "2023-09-01","2023-10-06","2023-11-03","2023-12-08",
    "2024-01-05","2024-02-02","2024-03-08","2024-04-05",
    "2024-05-03","2024-06-07","2024-07-05","2024-08-02",
    "2024-09-06","2024-10-04","2024-11-01","2024-12-06",
    "2025-01-10","2025-02-07","2025-03-07","2025-04-04",
])

# ── 3. Sentiment Proxy (VIX-based) ────────────────────────────
print("\n2. Computing sentiment proxy from VIX dynamics...")
vix_close = vix[["Close"]].copy()
vix_close.columns = ["vix"]
vix_close.index = pd.to_datetime(vix_close.index)
vix_ret = vix_close["vix"].pct_change()
vix_close["sentiment"] = (-vix_ret.rolling(5).mean() * 10).clip(-1, 1).fillna(0.0)
print(f"   Bullish days (>0.1):  {(vix_close['sentiment'] > 0.1).sum()}")
print(f"   Bearish days (<-0.1): {(vix_close['sentiment'] < -0.1).sum()}")

# ── 4. Regime Classifier ─────────────────────────────────────
print("\n3. Classifying market regimes...")

def classify_regime(date, vix_val, sentiment, macro_dates):
    if date.normalize() in macro_dates:
        return "Event"
    if vix_val >= 30:
        return "Crisis"
    if vix_val >= 20:
        return "Elevated"
    if sentiment > 0.1:
        return "Quiet_Bullish"
    elif sentiment < -0.1:
        return "Quiet_Bearish"
    return "Quiet"

vix_close["regime"] = [
    classify_regime(d, v, s, macro_dates)
    for d, v, s in zip(vix_close.index, vix_close["vix"], vix_close["sentiment"])
]
vix_close.to_csv("data/regime.csv")
print("   Regime distribution:")
print(vix_close["regime"].value_counts())

# ── 5. RSI ────────────────────────────────────────────────────
def compute_rsi(close, period=14):
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss
    return 100 - (100 / (1 + rs))

# ── 6. Regime-Adaptive Signal Generation ─────────────────────
def generate_signals(df, regime_df, n=20):
    """
    Regime-adaptive strategy:
    - Quiet / Quiet_Bearish  → Mean Reversion (buy lower band, sell at MA)
    - Quiet_Bullish / Elevated → Breakout (buy upper band breakout, trail stop)
    - Event / Crisis         → No trade
    """
    close = df["Close"].squeeze()
    ma    = close.rolling(n).mean()
    std   = close.rolling(n).std()
    rsi   = compute_rsi(close)

    sig = pd.DataFrame(index=df.index)
    sig["close"]     = close
    sig["ma"]        = ma
    sig["std"]       = std
    sig["rsi"]       = rsi
    sig = sig.join(regime_df[["regime", "sentiment"]], how="left")
    sig["regime"]    = sig["regime"].fillna("Quiet")
    sig["sentiment"] = sig["sentiment"].fillna(0.0)
    sig["signal"]    = 0
    sig["strategy"]  = "none"

    for i in range(n+1, len(sig)):
        reg   = sig["regime"].iloc[i]
        c     = sig["close"].iloc[i]
        r     = sig["rsi"].iloc[i]
        ma_i  = sig["ma"].iloc[i]
        std_i = sig["std"].iloc[i]

        if reg in ["Event", "Crisis"]:
            continue

        upper = ma_i + 2.0 * std_i
        lower = ma_i - 2.0 * std_i

        if reg in ["Quiet", "Quiet_Bearish"]:
            # Mean Reversion: buy oversold at lower band
            if c <= lower and r < 40:
                sig.iloc[i, sig.columns.get_loc("signal")]   = 1
                sig.iloc[i, sig.columns.get_loc("strategy")] = "mean_reversion"

        elif reg in ["Quiet_Bullish", "Elevated"]:
            # Breakout: buy when price breaks above upper band with momentum
            if c >= upper and r > 55:
                sig.iloc[i, sig.columns.get_loc("signal")]   = 1
                sig.iloc[i, sig.columns.get_loc("strategy")] = "breakout"

    return sig

print("\n4. Generating regime-adaptive signals...")
nq_signals = generate_signals(nq, vix_close)
gc_signals = generate_signals(gc, vix_close)

nq_mr = (nq_signals["strategy"] == "mean_reversion").sum()
nq_bo = (nq_signals["strategy"] == "breakout").sum()
gc_mr = (gc_signals["strategy"] == "mean_reversion").sum()
gc_bo = (gc_signals["strategy"] == "breakout").sum()

print(f"   NQ: mean_reversion={nq_mr}, breakout={nq_bo}, total={nq_mr+nq_bo}")
print(f"   GC: mean_reversion={gc_mr}, breakout={gc_bo}, total={gc_mr+gc_bo}")
nq_signals.to_csv("data/nq_signals.csv")
gc_signals.to_csv("data/gc_signals.csv")

# ── 7. Backtest Engine ────────────────────────────────────────
def run_backtest(signals, label="", stop_pct=0.04):
    """
    Regime-adaptive exit:
    - Mean reversion: exit at MA (take profit) or stop loss
    - Breakout: trail stop at MA (let winners run)
    """
    capital     = 100000.0
    equity      = [capital]
    position    = 0
    entry_price = 0.0
    strategy    = "none"
    close       = signals["close"]

    for i in range(1, len(signals)):
        reg     = signals["regime"].iloc[i]
        sig     = signals["signal"].iloc[i]
        strat   = signals["strategy"].iloc[i]
        c_curr  = close.iloc[i]
        c_prev  = close.iloc[i-1]
        ma_curr = signals["ma"].iloc[i]
        pct     = (c_curr - c_prev) / c_prev if c_prev > 0 else 0

        if reg in ["Event", "Crisis"]:
            position = 0
            equity.append(equity[-1])
            continue

        # Entry
        if position == 0 and sig == 1:
            position    = 1
            entry_price = c_curr
            strategy    = strat

        # Exit logic depends on strategy type
        if position == 1:
            if strategy == "mean_reversion":
                # Exit at MA or stop loss
                if c_curr >= ma_curr:
                    position = 0
                elif c_curr <= entry_price * (1 - stop_pct):
                    position = 0
            elif strategy == "breakout":
                # Trail stop: exit below MA (let winners run)
                if c_curr < ma_curr:
                    position = 0
                elif c_curr <= entry_price * (1 - stop_pct * 1.5):
                    position = 0

        capital = equity[-1] * (1 + position * pct)
        equity.append(capital)

    eq      = pd.Series(equity, index=signals.index[:len(equity)])
    ret     = eq.pct_change().dropna()
    sharpe  = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    max_dd  = ((eq - eq.cummax()) / eq.cummax()).min()
    tot_ret = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0]
    print(f"\n   [{label}]")
    print(f"   Total Return: {tot_ret:.2%}")
    print(f"   Sharpe Ratio: {sharpe:.2f}")
    print(f"   Max Drawdown: {max_dd:.2%}")
    return eq, {"sharpe": sharpe, "return": tot_ret, "max_dd": max_dd}

# ── 8. Buy-and-Hold Benchmark ─────────────────────────────────
def buy_and_hold(df, label=""):
    close   = df["Close"].squeeze()
    eq      = 100000 * (close / close.iloc[0])
    ret     = eq.pct_change().dropna()
    sharpe  = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    max_dd  = ((eq - eq.cummax()) / eq.cummax()).min()
    tot_ret = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0]
    print(f"\n   [{label} Buy-and-Hold]")
    print(f"   Total Return: {tot_ret:.2%}")
    print(f"   Sharpe Ratio: {sharpe:.2f}")
    print(f"   Max Drawdown: {max_dd:.2%}")
    return eq

# ── 9. H2: Performance by Regime ─────────────────────────────
def backtest_by_regime(signals, label=""):
    print(f"\n   --- {label} Performance by Regime (H2) ---")
    for reg in ["Quiet", "Quiet_Bullish", "Quiet_Bearish", "Elevated"]:
        sub = signals[signals["regime"] == reg].copy()
        if len(sub) < 5:
            continue
        run_backtest(sub, reg)

# ── 10. H3: With vs Without Sentiment ────────────────────────
def generate_signals_no_sentiment(df, regime_df, n=20):
    vix_only = regime_df.copy()
    def classify_no_sent(date, vix_val, macro_dates):
        if date.normalize() in macro_dates:
            return "Event"
        if vix_val >= 30:
            return "Crisis"
        if vix_val >= 20:
            return "Elevated"
        return "Quiet"
    vix_only["regime"]    = [classify_no_sent(d, v, macro_dates) for d, v in zip(vix_only.index, vix_only["vix"])]
    vix_only["sentiment"] = 0.0
    return generate_signals(df, vix_only, n)

# ── 11. H4: Excluding Event Windows ──────────────────────────
def backtest_no_event(signals, label=""):
    filtered = signals[signals["regime"] != "Event"].copy()
    return run_backtest(filtered, label + " — Event Excluded")

# ── 12. H5: Dynamic Asset Selection ──────────────────────────
def dynamic_selection(nq_sig, gc_sig):
    capital     = 100000.0
    equity      = [capital]
    position    = 0
    entry_price = 0.0
    strategy    = "none"

    for i in range(1, len(nq_sig)):
        reg  = nq_sig["regime"].iloc[i]
        sent = nq_sig["sentiment"].iloc[i]

        if reg in ["Event", "Crisis"]:
            position = 0
            equity.append(equity[-1])
            continue

        # Asset selection based on regime + sentiment
        if reg in ["Quiet_Bullish", "Elevated"]:
            active = nq_sig  # Risk-on: prefer NQ in bullish/breakout regime
        elif reg == "Quiet_Bearish" or sent < -0.1:
            active = gc_sig  # Risk-off: prefer GC in bearish regime
        else:
            active = nq_sig  # Default: NQ

        sig     = active["signal"].iloc[i]
        strat   = active["strategy"].iloc[i]
        c_curr  = active["close"].iloc[i]
        c_prev  = active["close"].iloc[i-1]
        ma_curr = active["ma"].iloc[i]
        pct     = (c_curr - c_prev) / c_prev if c_prev > 0 else 0

        if position == 0 and sig == 1:
            position    = 1
            entry_price = c_curr
            strategy    = strat

        if position == 1:
            if strategy == "mean_reversion":
                if c_curr >= ma_curr:
                    position = 0
                elif c_curr <= entry_price * 0.96:
                    position = 0
            elif strategy == "breakout":
                if c_curr < ma_curr:
                    position = 0
                elif c_curr <= entry_price * 0.94:
                    position = 0

        capital = equity[-1] * (1 + position * pct)
        equity.append(capital)

    eq      = pd.Series(equity, index=nq_sig.index[:len(equity)])
    ret     = eq.pct_change().dropna()
    sharpe  = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    max_dd  = ((eq - eq.cummax()) / eq.cummax()).min()
    tot_ret = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0]
    print(f"\n   [Dynamic NQ/GC Selection]")
    print(f"   Total Return: {tot_ret:.2%}")
    print(f"   Sharpe Ratio: {sharpe:.2f}")
    print(f"   Max Drawdown: {max_dd:.2%}")
    return eq

# ── 13. Bootstrap ─────────────────────────────────────────────
def bootstrap_sharpe(equity, n_boot=1000):
    ret = equity.pct_change().dropna().values
    sharpes = []
    for _ in range(n_boot):
        sample = np.random.choice(ret, size=len(ret), replace=True)
        s = sample.mean() / sample.std() * np.sqrt(252) if sample.std() > 0 else 0
        sharpes.append(s)
    arr = np.array(sharpes)
    return np.percentile(arr, 2.5), np.percentile(arr, 97.5)

# ── 14. In-Sample / Out-of-Sample Split ──────────────────────
def split_signals(signals):
    is_sig  = signals[signals.index <= IS_END].copy()
    oos_sig = signals[signals.index >  IS_END].copy()
    return is_sig, oos_sig

# ── Run All ───────────────────────────────────────────────────
print("\n" + "="*55)
print("=== BENCHMARK: Buy-and-Hold ===")
nq_bh = buy_and_hold(nq, "NQ")
gc_bh = buy_and_hold(gc, "GC")

print("\n=== H1: Regime-Adaptive Strategy vs Benchmark ===")
nq_is,  nq_oos = split_signals(nq_signals)
gc_is,  gc_oos = split_signals(gc_signals)

print("\n[In-Sample: 2022-2023]")
nq_eq_is, _ = run_backtest(nq_is, "NQ In-Sample")
gc_eq_is, _ = run_backtest(gc_is, "GC In-Sample")

print("\n[Out-of-Sample: 2024-2025]")
nq_eq_oos, _ = run_backtest(nq_oos, "NQ Out-of-Sample")
gc_eq_oos, _ = run_backtest(gc_oos, "GC Out-of-Sample")

print("\n=== H2: Performance by Regime ===")
backtest_by_regime(nq_signals, "NQ")
backtest_by_regime(gc_signals, "GC")

print("\n=== H3: With Sentiment vs Without Sentiment ===")
nq_no_sent = generate_signals_no_sentiment(nq, vix_close)
gc_no_sent = generate_signals_no_sentiment(gc, vix_close)
print("\n   Without sentiment:")
run_backtest(nq_no_sent, "NQ — No Sentiment")
run_backtest(gc_no_sent, "GC — No Sentiment")
print("\n   With sentiment:")
run_backtest(nq_signals, "NQ — With Sentiment")
run_backtest(gc_signals, "GC — With Sentiment")

print("\n=== H4: Effect of Excluding Event Windows ===")
nq_ne, _ = backtest_no_event(nq_signals, "NQ")
gc_ne, _ = backtest_no_event(gc_signals, "GC")

print("\n=== H5: Dynamic Asset Selection ===")
dyn_eq = dynamic_selection(nq_signals, gc_signals)

print("\n=== Bootstrap Confidence Intervals ===")
ci_nq = bootstrap_sharpe(nq_eq_oos)
ci_gc = bootstrap_sharpe(gc_eq_oos)
ci_dy = bootstrap_sharpe(dyn_eq)
print(f"   NQ OOS:  95% CI = [{ci_nq[0]:.2f}, {ci_nq[1]:.2f}]")
print(f"   GC OOS:  95% CI = [{ci_gc[0]:.2f}, {ci_gc[1]:.2f}]")
print(f"   Dynamic: 95% CI = [{ci_dy[0]:.2f}, {ci_dy[1]:.2f}]")

# ── 15. Visualization ─────────────────────────────────────────
print("\nGenerating plots...")
fig, axes = plt.subplots(3, 1, figsize=(14, 12))

ax1 = axes[0]
ax1.plot(nq_bh.index, nq_bh.values, label="NQ Buy-and-Hold", alpha=0.5, color="gray")
ax1.plot(nq_eq_is.index, nq_eq_is.values, label="NQ Strategy (IS)", color="blue")
ax1.plot(nq_eq_oos.index, nq_eq_oos.values, label="NQ Strategy (OOS)", color="red")
ax1.axvline(pd.Timestamp(IS_END), color="black", linestyle="--", label="IS/OOS Split")
ax1.set_title("H1 — NQ: Regime-Adaptive Strategy vs Buy-and-Hold")
ax1.legend()
ax1.set_ylabel("Portfolio Value ($)")

ax2 = axes[1]
ax2.plot(gc_bh.index, gc_bh.values, label="GC Buy-and-Hold", alpha=0.5, color="gray")
ax2.plot(gc_eq_is.index, gc_eq_is.values, label="GC Strategy (IS)", color="blue")
ax2.plot(gc_eq_oos.index, gc_eq_oos.values, label="GC Strategy (OOS)", color="red")
ax2.axvline(pd.Timestamp(IS_END), color="black", linestyle="--")
ax2.set_title("H1 — GC: Regime-Adaptive Strategy vs Buy-and-Hold")
ax2.legend()
ax2.set_ylabel("Portfolio Value ($)")

ax3 = axes[2]
ax3.plot(dyn_eq.index, dyn_eq.values, label="Dynamic NQ/GC", color="green", linewidth=2)
ax3.plot(nq_bh.index, nq_bh.values, label="NQ Buy-and-Hold", alpha=0.4, color="blue")
ax3.plot(gc_bh.index, gc_bh.values, label="GC Buy-and-Hold", alpha=0.4, color="orange")
ax3.axvline(pd.Timestamp(IS_END), color="black", linestyle="--", label="IS/OOS Split")
ax3.set_title("H5 — Dynamic Asset Selection vs Benchmarks")
ax3.legend()
ax3.set_ylabel("Portfolio Value ($)")

plt.tight_layout()
plt.savefig("results/equity_curves.png", dpi=150)
print("Saved → results/equity_curves.png")

nq_bh.to_csv("results/nq_bh.csv")
gc_bh.to_csv("results/gc_bh.csv")
nq_eq_is.to_csv("results/nq_equity_is.csv")
nq_eq_oos.to_csv("results/nq_equity_oos.csv")
gc_eq_is.to_csv("results/gc_equity_is.csv")
gc_eq_oos.to_csv("results/gc_equity_oos.csv")
dyn_eq.to_csv("results/dynamic_equity.csv")
print("All results saved → results/")