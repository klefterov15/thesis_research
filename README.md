# ETF Index Inclusion Event Study

## Overview

This project investigates the impact of **ETF index inclusion events** on the statistical relationship between individual stocks and the ETF that tracks the index.

The core research question is:

> Does inclusion in an ETF increase the correlation, beta, and co-movement between a stock and the ETF?

This is motivated by financial literature showing that ETF inclusion can:
- Increase demand for underlying assets
- Create price pressure (index premium)
- Increase return comovement between assets :contentReference[oaicite:0]{index=0}

---

## Methodology

The project is based on an **event study framework**, a standard approach in financial econometrics used to measure the impact of specific events on asset prices :contentReference[oaicite:1]{index=1}.

### Key Steps:

1. **Data Collection**
   - Stock + ETF price data (via `yfinance`)

2. **Event Definition**
   - Inclusion date = event time \( t^* \)

3. **Window Splitting**
   - Pre-event window
   - Post-event window

4. **Metric Estimation**
   - Drift (μ)
   - Volatility (σ)
   - Correlation (ρ)
   - Beta (β)
   - R²

5. **Structural Break Test**
   - Chow test for detecting regime change

6. **Monte Carlo Simulation (optional)**
   - Geometric Brownian Motion (GBM)
   - Correlated shocks via Cholesky decomposition

7. **Cross-Sectional Analysis**
   - Δρ = ρ_post − ρ_pre across many stocks

---

## Key Idea

ETF inclusion events can affect asset prices and their statistical relationships due to changes in demand and market structure.

This project focuses on measuring these effects through:

- Changes in correlation (Δρ)
- Changes in beta (Δβ)
- Structural breaks in return relationships

---