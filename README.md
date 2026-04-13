# Regime-Adaptive Trading System: Bollinger+RSI on NQ & GC Futures

**Mémoire de fin d'études — Sorbonne Data Analytics, Université Paris 1 Panthéon-Sorbonne**
**Étudiante : Jiwon Yi | 2025-2026**

---

## Overview

This project implements a **regime-adaptive algorithmic trading system** applied to Nasdaq Futures (NQ) and Gold Futures (GC) over the period 2022–2025.

The core contribution is a **3-dimensional market regime classifier** combining:
- **VIX** — volatility proxy (Quiet / Elevated / Crisis)
- **Macro calendar** — FOMC, CPI, NFP event windows → Event regime
- **Sentiment proxy** — VIX 5-day return dynamics (Quiet_Bullish / Quiet_Bearish)

Based on the detected regime, the system applies a **dual-logic adaptive strategy**:
- **Mean reversion** (Quiet, Quiet_Bearish) — buy lower Bollinger band + RSI < 40, exit at MA
- **Breakout** (Quiet_Bullish, Elevated) — buy upper band breakout + RSI > 55, trail stop at MA

---

## Research Hypotheses

| # | Hypothesis |
|---|-----------|
| H1 | Regime-adaptive strategy outperforms buy-and-hold on risk-adjusted basis |
| H2 | Performance varies significantly across market regimes |
| H3 | Sentiment proxy improves regime classification and strategy performance |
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

**Bootstrap 95% CI for Dynamic Sharpe: [0.19, 1.98] — excludes zero**

### Performance by Regime (H2)

| Regime | NQ Sharpe | GC Sharpe |
|--------|-----------|-----------|
| Quiet_Bullish | 3.28 | 3.28 |
| Elevated | 1.49 | 2.61 |
| Quiet | -1.30 | -1.23 |
| Quiet_Bearish | -2.37 | -1.91 |

---

## Project Structure

```
Paris1_nasdaqandgold/
├── main.py          # Full pipeline: data → regime → signals → backtest
├── visualize.py     # Result visualization (5 figures)
├── data/            # CSV data files (prices, signals, regime, sentiment)
└── results/         # Equity curves and performance charts
```

---

## How to Run

```bash
pip install yfinance pandas numpy matplotlib
python main.py
python visualize.py
```

---

## Methodology

**Data sources:**
- Yahoo Finance: NQ, GC, VIX daily (2022–2025)
- Macro calendar: FOMC, CPI, NFP dates (hardcoded)
- Sentiment proxy: VIX 5-day return dynamics (no external API)

**Regime classifier — 6 regimes:**
1. Event — macro window → suspended
2. Crisis — VIX ≥ 30 → no positions
3. Elevated — 20 ≤ VIX < 30 → breakout + GC
4. Quiet_Bullish — positive sentiment → breakout + NQ
5. Quiet_Bearish — negative sentiment → strict mean reversion + GC
6. Quiet — neutral → standard mean reversion

**Period rationale:** 2022–2025 covers Fed tightening cycle (+500bp), CPI peak (9.1%), SVB crisis, and normalization — exceptional regime diversity for backtesting.

---

## References

- Bollinger, J. (2001). Bollinger on Bollinger Bands. McGraw-Hill.
- Brock et al. (1992). Journal of Finance, 47(5).
- Efron & Tibshirani (1993). An Introduction to the Bootstrap.
- Fleming & Remolona (1999). Journal of Finance, 54(5).
- Hamilton (1989). Econometrica, 57(2).
- Shiller (2000). Irrational Exuberance. Princeton UP.
- Tetlock (2007). Journal of Finance, 62(3).
- Whaley (2000). Journal of Portfolio Management, 26(3).
