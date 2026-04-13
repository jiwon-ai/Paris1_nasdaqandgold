# Regime-Adaptive Trading System: Bollinger+RSI on NQ & GC Futures

**Mémoire de fin d'études — Sorbonne Data Analytics, Université Paris 1 Panthéon-Sorbonne**
**Étudiante : Jiwon Yi | 2025-2026**

---

## Overview

This project implements a regime-adaptive algorithmic trading system applied to Nasdaq Futures (NQ) and Gold Futures (GC) over the period 2022–2025.

The core contribution is a **3-dimensional market regime classifier** combining:
- **VIX** — volatility proxy (Quiet / Elevated / Crisis)
- **Macro calendar** — FOMC, CPI, NFP event windows (Event regime)
- **Sentiment proxy** — VIX dynamics as a sentiment approximation (Quiet_Bullish / Quiet_Bearish)

Based on the detected regime, the system applies a **dual-logic strategy**:
- **Mean reversion** (Quiet, Quiet_Bearish) — buy lower Bollinger band + RSI < 40
- **Breakout** (Quiet_Bullish, Elevated) — buy upper band breakout + RSI > 55

---

## Research Hypotheses

| # | Hypothesis |
|---|-----------|
| H1 | Regime-adaptive strategy outperforms buy-and-hold on risk-adjusted basis |
| H2 | Performance varies significantly across market regimes |
| H3 | Sentiment proxy improves regime classification and performance |
| H4 | Excluding macro event windows reduces maximum drawdown |
| H5 | Dynamic NQ/GC selection outperforms individual asset strategies |

---

## Key Results (2022–2025)

| Strategy | Total Return | Sharpe | Max Drawdown |
|----------|-------------|--------|--------------|
| NQ Buy-and-Hold | +55.74% | 0.58 | -34.92% |
| GC Buy-and-Hold | +142.86% | 1.45 | -20.43% |
| NQ Strategy (OOS) | -1.96% | -0.12 | -10.29% |
| GC Strategy (OOS) | +9.59% | 0.61 | -6.73% |
| **Dynamic NQ/GC** | **+20.36%** | **1.11** | **-4.48%** |

Bootstrap 95% CI for Dynamic Sharpe: **[0.19, 1.98]** — excludes zero ✅

---

## Project Structure

```
Paris1_nasdaqandgold/
├── main.py          # Full pipeline: data → regime → signals → backtest
├── visualize.py     # Result visualization (6 figures)
├── data/            # CSV data files (prices, signals, regime labels)
└── results/         # Equity curves, performance charts
```

---

## How to Run

```bash
# Install dependencies
pip install yfinance pandas numpy matplotlib

# Run full backtest
python main.py

# Generate visualizations
python visualize.py
```

---

## Methodology

**Data sources:** Yahoo Finance (NQ, GC, VIX daily), macro event calendar (hardcoded FOMC/CPI/NFP dates 2022–2025)

**Backtest protocol:**
- In-sample: 2022–2023 (system design)
- Out-of-sample: 2024–2025 (validation)
- Returns normalized as percentage changes for cross-asset comparability
- Statistical validation via bootstrap resampling (n=1,000)

**Period rationale:** 2022–2025 covers a complete monetary tightening cycle (Fed funds rate 0.25% → 5.25%), post-COVID inflation peak (CPI 9.1% June 2022), SVB crisis (March 2023), and progressive normalization — providing an exceptionally diverse set of market regimes for testing.

---

## References

- Bollinger, J. (2001). *Bollinger on Bollinger Bands*. McGraw-Hill.
- Brock, W., Lakonishok, J., & LeBaron, B. (1992). Journal of Finance, 47(5).
- Efron, B., & Tibshirani, R.J. (1993). *An Introduction to the Bootstrap*.
- Fleming, M.J., & Remolona, E.M. (1999). Journal of Finance, 54(5).
- Hamilton, J.D. (1989). Econometrica, 57(2).
- Whaley, R.E. (2000). Journal of Portfolio Management, 26(3).
