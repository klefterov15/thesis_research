# ── Dependencies ─────────────────────────────────────────────────────────────
# pip install yfinance numpy pandas scipy matplotlib statsmodels

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import statsmodels.api as sm
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════════════════════
# 0. CONFIG — swap these lines for any inclusion event
# ═════════════════════════════════════════════════════════════════════════════
STOCK_TICKER   = "KKR"
ETF_TICKER     = "SPY"
INCLUSION_DATE = "2024-10-18"   # event date

WINDOW_DAYS = 252               # trading days on each side of event
ROLL_WINDOW = 60                # rolling correlation window
N_SIMS      = 500               # Monte Carlo paths
dt          = 1 / 252

np.random.seed(42)

# ═════════════════════════════════════════════════════════════════════════════
# 1. DOWNLOAD & ALIGN REAL DATA
# ═════════════════════════════════════════════════════════════════════════════
t_star  = pd.Timestamp(INCLUSION_DATE)
t_start = t_star - pd.DateOffset(days=int(WINDOW_DAYS * 1.8))
t_end   = t_star + pd.DateOffset(days=int(WINDOW_DAYS * 1.8))

raw = yf.download(
    [STOCK_TICKER, ETF_TICKER],
    start=t_start,
    end=t_end,
    auto_adjust=True,
    progress=False
)["Close"]

# Robust renaming: do not assume alphabetical order
if isinstance(raw, pd.Series):
    raise ValueError("Only one ticker was returned. Check ticker symbols.")

raw = raw.rename(columns={
    STOCK_TICKER: "Stock",
    ETF_TICKER: "ETF"
}).dropna()

missing_cols = {"Stock", "ETF"} - set(raw.columns)
if missing_cols:
    raise ValueError(f"Missing expected columns after download: {missing_cols}")

log_ret = np.log(raw / raw.shift(1)).dropna()

# Split around event
pre = log_ret[log_ret.index < t_star].tail(WINDOW_DAYS)
post = log_ret[log_ret.index >= t_star].head(WINDOW_DAYS)

if len(pre) < 30 or len(post) < 30:
    raise ValueError(
        f"Not enough data around the event date. "
        f"Pre={len(pre)} days, Post={len(post)} days."
    )

print(f"Pre-inclusion:  {len(pre)} days  ({pre.index[0].date()} → {pre.index[-1].date()})")
print(f"Post-inclusion: {len(post)} days ({post.index[0].date()} → {post.index[-1].date()})")

# ═════════════════════════════════════════════════════════════════════════════
# 2. ESTIMATE PARAMETERS FROM REAL DATA
# ═════════════════════════════════════════════════════════════════════════════
def estimate_gbm_params(log_ret_series: pd.Series) -> tuple[float, float]:
    """
    Estimate annualized GBM drift and volatility from daily log-returns.
    For GBM:
        log-return mean ≈ (mu - 0.5*sigma^2) * dt
    so:
        mu ≈ mean(log-ret)*252 + 0.5*sigma_daily^2*252
    """
    mu_daily = log_ret_series.mean()
    sigma_daily = log_ret_series.std()

    mu = mu_daily * 252 + 0.5 * (sigma_daily ** 2) * 252
    sigma = sigma_daily * np.sqrt(252)
    return float(mu), float(sigma)

def estimate_correlation(ret_a: pd.Series, ret_b: pd.Series) -> float:
    return float(np.corrcoef(ret_a, ret_b)[0, 1])

def estimate_beta(stock_ret: pd.Series, etf_ret: pd.Series) -> tuple[float, float]:
    """OLS beta of stock returns on ETF returns."""
    X = sm.add_constant(etf_ret)
    result = sm.OLS(stock_ret, X).fit()
    return float(result.params.iloc[1]), float(result.rsquared)

# ETF parameters
mu_etf_pre, sigma_etf_pre = estimate_gbm_params(pre["ETF"])
mu_etf_post, sigma_etf_post = estimate_gbm_params(post["ETF"])

# Stock parameters
mu_stock_pre, sigma_stock_pre = estimate_gbm_params(pre["Stock"])
mu_stock_post, sigma_stock_post = estimate_gbm_params(post["Stock"])

# Correlations
rho_pre = estimate_correlation(pre["Stock"], pre["ETF"])
rho_post = estimate_correlation(post["Stock"], post["ETF"])

# Betas
beta_pre, r2_pre = estimate_beta(pre["Stock"], pre["ETF"])
beta_post, r2_post = estimate_beta(post["Stock"], post["ETF"])

print(f"\n{'─'*56}")
print(f"{'Metric':<26}{'Pre-inclusion':>14}{'Post-inclusion':>16}")
print(f"{'─'*56}")
print(f"{'Stock mu (ann.)':<26}{mu_stock_pre:>14.3f}{mu_stock_post:>16.3f}")
print(f"{'Stock sigma (ann.)':<26}{sigma_stock_pre:>14.3f}{sigma_stock_post:>16.3f}")
print(f"{'ETF mu (ann.)':<26}{mu_etf_pre:>14.3f}{mu_etf_post:>16.3f}")
print(f"{'ETF sigma (ann.)':<26}{sigma_etf_pre:>14.3f}{sigma_etf_post:>16.3f}")
print(f"{'Correlation w/ ETF':<26}{rho_pre:>14.3f}{rho_post:>16.3f}")
print(f"{'Beta w/ ETF':<26}{beta_pre:>14.3f}{beta_post:>16.3f}")
print(f"{'R² w/ ETF':<26}{r2_pre:>14.3f}{r2_post:>16.3f}")
print(f"{'─'*56}")

# ═════════════════════════════════════════════════════════════════════════════
# 3. CHOW TEST — structural break in Stock ~ ETF regression
# ═════════════════════════════════════════════════════════════════════════════
def chow_test(pre_x, pre_y, post_x, post_y):
    """
    Chow test for structural break:
    H0: one regression fits both periods equally well.
    """
    def rss(x, y):
        X = sm.add_constant(x)
        return sm.OLS(y, X).fit().ssr

    pre_x = np.asarray(pre_x)
    pre_y = np.asarray(pre_y)
    post_x = np.asarray(post_x)
    post_y = np.asarray(post_y)

    full_x = np.concatenate([pre_x, post_x])
    full_y = np.concatenate([pre_y, post_y])

    rss_full = rss(full_x, full_y)
    rss_pre = rss(pre_x, pre_y)
    rss_post = rss(post_x, post_y)

    k = 2  # intercept + slope
    n = len(full_x)

    denominator_df = n - 2 * k
    if denominator_df <= 0:
        raise ValueError("Not enough observations for Chow test.")

    F = ((rss_full - rss_pre - rss_post) / k) / ((rss_pre + rss_post) / denominator_df)
    p = 1 - stats.f.cdf(F, k, denominator_df)
    return float(F), float(p)

F_stat, p_val = chow_test(
    pre["ETF"].values, pre["Stock"].values,
    post["ETF"].values, post["Stock"].values
)

print("\nChow structural break test at inclusion date:")
print(f"  F = {F_stat:.3f}, p = {p_val:.4f} "
      f"{'*** significant' if p_val < 0.05 else '(not significant)'}")

# ═════════════════════════════════════════════════════════════════════════════
# 4. REGIME-SWITCHING GBM SIMULATION
#    Phase 1 uses rho_pre, Phase 2 uses rho_post
# ═════════════════════════════════════════════════════════════════════════════
n_pre = len(pre)
n_post = len(post)

pre_price_mask = raw.index < t_star
if pre_price_mask.sum() == 0:
    raise ValueError("No raw prices found before inclusion date.")

S0_stock = float(raw.loc[pre_price_mask, "Stock"].iloc[-1])
S0_etf = float(raw.loc[pre_price_mask, "ETF"].iloc[-1])

def cholesky_corr(rho: float) -> np.ndarray:
    """Cholesky factor for 2x2 correlation matrix."""
    rho = float(np.clip(rho, -0.9999, 0.9999))
    C = np.array([[1.0, rho], [rho, 1.0]])
    return np.linalg.cholesky(C)

def simulate_gbm_phase(Z: np.ndarray, mu: float, sigma: float, S_init, n_steps: int) -> np.ndarray:
    """
    Vectorized GBM simulation.
    Z shape: (N_SIMS, n_steps)
    Returns shape: (N_SIMS, n_steps + 1), including initial point.
    """
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    increments = drift + diffusion
    log_paths = np.cumsum(increments, axis=1)

    if np.isscalar(S_init):
        start = np.full((Z.shape[0], 1), float(S_init))
    else:
        start = np.asarray(S_init).reshape(-1, 1)

    return start * np.exp(np.hstack([np.zeros((Z.shape[0], 1)), log_paths]))

# Phase 1: correlated with rho_pre
L_pre = cholesky_corr(rho_pre)
Z_pre_raw = np.random.standard_normal((N_SIMS, n_pre, 2))
Z_pre_cor = Z_pre_raw @ L_pre.T

paths_etf_pre = simulate_gbm_phase(
    Z_pre_cor[:, :, 0], mu_etf_pre, sigma_etf_pre, S0_etf, n_pre
)
paths_stock_pre = simulate_gbm_phase(
    Z_pre_cor[:, :, 1], mu_stock_pre, sigma_stock_pre, S0_stock, n_pre
)

# Phase 2: correlated with rho_post
L_post = cholesky_corr(rho_post)
Z_post_raw = np.random.standard_normal((N_SIMS, n_post, 2))
Z_post_cor = Z_post_raw @ L_post.T

S_start_etf = paths_etf_pre[:, -1]
S_start_stock = paths_stock_pre[:, -1]

paths_etf_post = simulate_gbm_phase(
    Z_post_cor[:, :, 0], mu_etf_post, sigma_etf_post, S_start_etf, n_post
)
paths_stock_post = simulate_gbm_phase(
    Z_post_cor[:, :, 1], mu_stock_post, sigma_stock_post, S_start_stock, n_post
)

# Stitch phases, dropping duplicate starting point of phase 2
paths_etf = np.hstack([paths_etf_pre, paths_etf_post[:, 1:]])
paths_stock = np.hstack([paths_stock_pre, paths_stock_post[:, 1:]])

def realised_corr(paths_a: np.ndarray, paths_b: np.ndarray, n_pre_steps: int) -> tuple[float, float]:
    """
    Compute average realized correlations across simulations.
    Returns correlations for:
      - phase 1: first n_pre_steps returns
      - phase 2: remaining returns
    """
    ret_a = np.diff(np.log(paths_a), axis=1)
    ret_b = np.diff(np.log(paths_b), axis=1)

    corr_pre_vals = []
    corr_post_vals = []

    for i in range(paths_a.shape[0]):
        c1 = np.corrcoef(ret_a[i, :n_pre_steps], ret_b[i, :n_pre_steps])[0, 1]
        c2 = np.corrcoef(ret_a[i, n_pre_steps:], ret_b[i, n_pre_steps:])[0, 1]
        corr_pre_vals.append(c1)
        corr_post_vals.append(c2)

    return float(np.mean(corr_pre_vals)), float(np.mean(corr_post_vals))

rc_pre, rc_post = realised_corr(paths_stock, paths_etf, n_pre)

print("\nSimulated realized correlations:")
print(f"  Phase 1 (target {rho_pre:.2f}): {rc_pre:.3f}")
print(f"  Phase 2 (target {rho_post:.2f}): {rc_post:.3f}")

# ═════════════════════════════════════════════════════════════════════════════
# 5. ROLLING CORRELATION
# ═════════════════════════════════════════════════════════════════════════════
full_ret = pd.concat([pre, post]).sort_index()
roll_corr = full_ret["Stock"].rolling(ROLL_WINDOW).corr(full_ret["ETF"])

# ═════════════════════════════════════════════════════════════════════════════
# 6. VISUALIZATION
# ═════════════════════════════════════════════════════════════════════════════
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :])   # real prices
ax2 = fig.add_subplot(gs[1, 0])   # rolling correlation
ax3 = fig.add_subplot(gs[1, 1])   # beta comparison
ax4 = fig.add_subplot(gs[2, :])   # simulated fan chart

# Panel 1: real prices normalized to 100 at t*
base_stock = raw["Stock"].asof(t_star)
base_etf = raw["ETF"].asof(t_star)

if pd.isna(base_stock) or pd.isna(base_etf):
    raise ValueError("Could not find prices at or before the inclusion date for normalization.")

norm_stock = raw["Stock"] / base_stock * 100
norm_etf = raw["ETF"] / base_etf * 100

ax1.plot(norm_stock.index, norm_stock, lw=1.5, color="#534AB7", label=STOCK_TICKER)
ax1.plot(norm_etf.index, norm_etf, lw=1.5, color="#1D9E75", label=ETF_TICKER, alpha=0.8)
ax1.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label=f"Event ({INCLUSION_DATE})")

ymin = min(norm_stock.min(), norm_etf.min()) * 0.95
ymax = max(norm_stock.max(), norm_etf.max()) * 1.05

ax1.fill_betweenx(
    [ymin, ymax], pre.index[0], t_star,
    alpha=0.04, color="#534AB7", label="Pre window"
)
ax1.fill_betweenx(
    [ymin, ymax], t_star, post.index[-1],
    alpha=0.04, color="#1D9E75", label="Post window"
)

ax1.set_title(
    f"Real prices — {STOCK_TICKER} vs {ETF_TICKER} (indexed to 100 at event)",
    fontsize=11
)
ax1.legend(fontsize=8, ncol=5)

# Panel 2: rolling correlation
ax2.plot(roll_corr.index, roll_corr.values, lw=1.5, color="#534AB7")
ax2.axvline(t_star, color="#D85A30", lw=1.5, ls="--")
ax2.axhline(rho_pre, color="#1D9E75", lw=1, ls=":", alpha=0.7, label=f"Mean pre ρ = {rho_pre:.2f}")
ax2.axhline(rho_post, color="#D85A30", lw=1, ls=":", alpha=0.7, label=f"Mean post ρ = {rho_post:.2f}")
ax2.set_ylim(-0.2, 1.0)
ax2.set_title(f"Rolling {ROLL_WINDOW}-day correlation with {ETF_TICKER}", fontsize=10)
ax2.legend(fontsize=8)

# Panel 3: beta comparison
bars = ax3.bar(
    ["Pre-inclusion", "Post-inclusion"],
    [beta_pre, beta_post],
    color=["#AFA9EC", "#534AB7"],
    width=0.45,
    edgecolor="white"
)

for bar, r2 in zip(bars, [r2_pre, r2_post]):
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"R² = {r2:.2f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax3.set_title(f"OLS beta of {STOCK_TICKER} on {ETF_TICKER}", fontsize=10)
ax3.set_ylabel("Beta")
ax3.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.5)

# Panel 4: simulated fan chart
# Need one extra date because path includes the initial point
sim_dates = pd.DatetimeIndex(
    [pre.index[0] - pd.tseries.offsets.BDay(1)] + list(pre.index) + list(post.index)
)

fan_stock = paths_stock / paths_stock[:, [0]] * 100
fan_etf = paths_etf / paths_etf[:, [0]] * 100

for i in range(min(80, N_SIMS)):
    ax4.plot(sim_dates, fan_stock[i], lw=0.4, color="#534AB7", alpha=0.06)

ax4.plot(
    sim_dates, np.median(fan_stock, axis=0),
    lw=2, color="#534AB7", label=f"{STOCK_TICKER} median sim"
)
ax4.plot(
    sim_dates, np.median(fan_etf, axis=0),
    lw=2, color="#1D9E75", label=f"{ETF_TICKER} median sim"
)

ax4.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label="Inclusion event")
ax4.set_title(f"Simulated paths — {N_SIMS} Monte Carlo paths (indexed to 100)", fontsize=10)
ax4.legend(fontsize=9)

plt.suptitle(
    f"Index inclusion event study: {STOCK_TICKER} vs {ETF_TICKER}\n"
    f"Chow test: F={F_stat:.2f}, p={p_val:.4f} | "
    f"ρ: {rho_pre:.2f} → {rho_post:.2f} | "
    f"β: {beta_pre:.2f} → {beta_post:.2f}",
    fontsize=12,
    y=1.01
)

plt.savefig("inclusion_event_study.png", dpi=150, bbox_inches="tight")
plt.show()