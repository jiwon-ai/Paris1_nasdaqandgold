import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Load results ──────────────────────────────────────────────
nq_bh     = pd.read_csv("results/nq_bh.csv", index_col=0, parse_dates=True).squeeze()
gc_bh     = pd.read_csv("results/gc_bh.csv", index_col=0, parse_dates=True).squeeze()
nq_is     = pd.read_csv("results/nq_equity_is.csv", index_col=0, parse_dates=True).squeeze()
nq_oos    = pd.read_csv("results/nq_equity_oos.csv", index_col=0, parse_dates=True).squeeze()
gc_is     = pd.read_csv("results/gc_equity_is.csv", index_col=0, parse_dates=True).squeeze()
gc_oos    = pd.read_csv("results/gc_equity_oos.csv", index_col=0, parse_dates=True).squeeze()
dyn_eq    = pd.read_csv("results/dynamic_equity.csv", index_col=0, parse_dates=True).squeeze()

IS_END = "2023-12-31"

# ── Figure 1: Equity Curves ───────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(12, 14))
fig.suptitle("Regime-Adaptive Strategy — Equity Curves (2022–2025)", fontsize=14, fontweight='bold', y=1.01)

ax1 = axes[0]
ax1.plot(nq_bh.index, nq_bh.values, label="NQ Buy-and-Hold", alpha=0.5, color="gray", linewidth=1.5)
ax1.plot(nq_is.index, nq_is.values, label="NQ Strategy (In-Sample)", color="steelblue", linewidth=2)
ax1.plot(nq_oos.index, nq_oos.values, label="NQ Strategy (Out-of-Sample)", color="crimson", linewidth=2)
ax1.axvline(pd.Timestamp(IS_END), color="black", linestyle="--", linewidth=1, label="IS/OOS Split (Dec 2023)")
ax1.set_title("H1 — NQ Nasdaq Futures: Strategy vs Buy-and-Hold", fontsize=11)
ax1.legend(fontsize=9)
ax1.set_ylabel("Portfolio Value ($)")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax1.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.plot(gc_bh.index, gc_bh.values, label="GC Buy-and-Hold", alpha=0.5, color="gray", linewidth=1.5)
ax2.plot(gc_is.index, gc_is.values, label="GC Strategy (In-Sample)", color="steelblue", linewidth=2)
ax2.plot(gc_oos.index, gc_oos.values, label="GC Strategy (Out-of-Sample)", color="crimson", linewidth=2)
ax2.axvline(pd.Timestamp(IS_END), color="black", linestyle="--", linewidth=1)
ax2.set_title("H1 — GC Gold Futures: Strategy vs Buy-and-Hold", fontsize=11)
ax2.legend(fontsize=9)
ax2.set_ylabel("Portfolio Value ($)")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax2.grid(True, alpha=0.3)

ax3 = axes[2]
ax3.plot(nq_bh.index, nq_bh.values, label="NQ Buy-and-Hold", alpha=0.4, color="steelblue", linewidth=1.5)
ax3.plot(gc_bh.index, gc_bh.values, label="GC Buy-and-Hold", alpha=0.4, color="goldenrod", linewidth=1.5)
ax3.plot(dyn_eq.index, dyn_eq.values, label="Dynamic NQ/GC Selection", color="darkgreen", linewidth=2.5)
ax3.axvline(pd.Timestamp(IS_END), color="black", linestyle="--", linewidth=1, label="IS/OOS Split")
ax3.set_title("H5 — Dynamic Asset Selection vs Benchmarks", fontsize=11)
ax3.legend(fontsize=9)
ax3.set_ylabel("Portfolio Value ($)")
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/fig1_equity_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved → results/fig1_equity_curves.png")

# ── Figure 2: Performance by Regime (H2) ─────────────────────
regimes   = ["Quiet_Bullish", "Elevated", "Quiet", "Quiet_Bearish"]
nq_sharpe = [3.28, 1.49, -1.30, -2.37]
gc_sharpe = [3.28, 2.61, -1.23, -1.91]

x = np.arange(len(regimes))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, nq_sharpe, width, label="NQ Nasdaq", color="steelblue", alpha=0.85)
bars2 = ax.bar(x + width/2, gc_sharpe, width, label="GC Gold", color="goldenrod", alpha=0.85)

ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
ax.set_xlabel("Market Regime", fontsize=11)
ax.set_ylabel("Annualized Sharpe Ratio", fontsize=11)
ax.set_title("H2 — Sharpe Ratio by Market Regime (2022–2025)", fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(regimes, fontsize=10)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + (0.05 if h >= 0 else -0.15),
            f"{h:.2f}", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + (0.05 if h >= 0 else -0.15),
            f"{h:.2f}", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("results/fig2_regime_performance.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved → results/fig2_regime_performance.png")

# ── Figure 3: H3 Sentiment Effect ────────────────────────────
labels   = ["NQ\nNo Sentiment", "NQ\nWith Sentiment", "GC\nNo Sentiment", "GC\nWith Sentiment"]
returns  = [-7.07, 4.33, 12.36, 25.18]
sharpes  = [-0.31, 0.20, 0.53, 0.84]
colors   = ["#d9534f", "#5cb85c", "#d9534f", "#5cb85c"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
fig.suptitle("H3 — Marginal Contribution of Sentiment Proxy", fontsize=13, fontweight='bold')

bars = ax1.bar(labels, returns, color=colors, alpha=0.85, edgecolor='white')
ax1.axhline(0, color='black', linewidth=0.8)
ax1.set_ylabel("Total Return (%)", fontsize=11)
ax1.set_title("Total Return: With vs Without Sentiment", fontsize=11)
ax1.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, returns):
    ax1.text(bar.get_x() + bar.get_width()/2,
             val + (0.5 if val >= 0 else -1.5),
             f"{val:.2f}%", ha='center', fontsize=10, fontweight='bold')

bars2 = ax2.bar(labels, sharpes, color=colors, alpha=0.85, edgecolor='white')
ax2.axhline(0, color='black', linewidth=0.8)
ax2.set_ylabel("Sharpe Ratio", fontsize=11)
ax2.set_title("Sharpe Ratio: With vs Without Sentiment", fontsize=11)
ax2.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars2, sharpes):
    ax2.text(bar.get_x() + bar.get_width()/2,
             val + (0.02 if val >= 0 else -0.06),
             f"{val:.2f}", ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig("results/fig3_sentiment_effect.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved → results/fig3_sentiment_effect.png")

# ── Figure 4: H5 Dynamic Selection Summary ───────────────────
strategies = ["NQ Strategy", "GC Strategy", "Dynamic\nNQ/GC"]
tot_ret    = [4.33, 25.18, 20.36]
sharpes    = [0.20, 0.84, 1.11]
drawdowns  = [-13.81, -6.73, -4.48]

fig, axes = plt.subplots(1, 3, figsize=(14, 6))
fig.suptitle("H5 — Dynamic Asset Selection vs Individual Strategies", fontsize=13, fontweight='bold')

colors = ["steelblue", "goldenrod", "darkgreen"]

axes[0].bar(strategies, tot_ret, color=colors, alpha=0.85)
axes[0].set_title("Total Return (%)", fontsize=11)
axes[0].set_ylabel("Return (%)")
axes[0].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(tot_ret):
    axes[0].text(i, v + 0.3, f"{v:.2f}%", ha='center', fontsize=10, fontweight='bold')

axes[1].bar(strategies, sharpes, color=colors, alpha=0.85)
axes[1].set_title("Sharpe Ratio", fontsize=11)
axes[1].set_ylabel("Sharpe")
axes[1].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(sharpes):
    axes[1].text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')

axes[2].bar(strategies, drawdowns, color=colors, alpha=0.85)
axes[2].set_title("Max Drawdown (%)", fontsize=11)
axes[2].set_ylabel("Drawdown (%)")
axes[2].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(drawdowns):
    axes[2].text(i, v - 0.3, f"{v:.2f}%", ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig("results/fig4_dynamic_selection.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved → results/fig4_dynamic_selection.png")

# ── Figure 5: Bootstrap Distribution ─────────────────────────
np.random.seed(42)
dyn_ret = dyn_eq.pct_change().dropna().values
boot_sharpes = []
for _ in range(1000):
    sample = np.random.choice(dyn_ret, size=len(dyn_ret), replace=True)
    s = sample.mean() / sample.std() * np.sqrt(252) if sample.std() > 0 else 0
    boot_sharpes.append(s)

boot_sharpes = np.array(boot_sharpes)
ci_low  = np.percentile(boot_sharpes, 2.5)
ci_high = np.percentile(boot_sharpes, 97.5)

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(boot_sharpes, bins=50, color="steelblue", alpha=0.7, edgecolor='white')
ax.axvline(boot_sharpes.mean(), color='darkblue', linewidth=2, label=f"Mean Sharpe: {boot_sharpes.mean():.2f}")
ax.axvline(ci_low,  color='crimson', linewidth=2, linestyle='--', label=f"95% CI Lower: {ci_low:.2f}")
ax.axvline(ci_high, color='crimson', linewidth=2, linestyle='--', label=f"95% CI Upper: {ci_high:.2f}")
ax.axvline(0, color='black', linewidth=1.5, linestyle='-', label="Sharpe = 0")
ax.set_xlabel("Sharpe Ratio", fontsize=11)
ax.set_ylabel("Frequency", fontsize=11)
ax.set_title("Bootstrap Distribution — Dynamic NQ/GC Sharpe Ratio (n=1,000)", fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/fig5_bootstrap.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved → results/fig5_bootstrap.png")

print("\nAll figures saved → results/")