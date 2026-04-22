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
# CONFIG — swap these lines for any inclusion event
# ═════════════════════════════════════════════════════════════════════════════
STOCK_TICKER   = "KKR"
ETF_TICKER     = "SPY"
INCLUSION_DATE = "2024-10-18"

WINDOW_DAYS = 252
ROLL_WINDOW = 60
N_SIMS      = 1000
dt          = 1 / 252

np.random.seed(42)


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def download_data(stock_ticker, etf_ticker, inclusion_date, window_days):
    t_star  = pd.Timestamp(inclusion_date)
    t_start = t_star - pd.DateOffset(days=int(window_days * 1.8))
    t_end   = t_star + pd.DateOffset(days=int(window_days * 1.8))

    raw = yf.download(
        [stock_ticker, etf_ticker],
        start=t_start,
        end=t_end,
        auto_adjust=True,
        progress=False
    )["Close"]

    if isinstance(raw, pd.Series):
        raise ValueError("Only one ticker was returned. Check ticker symbols.")

    raw = raw.rename(columns={stock_ticker: "Stock", etf_ticker: "ETF"}).dropna()

    missing_cols = {"Stock", "ETF"} - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns after download: {missing_cols}")

    return raw, t_star


def split_log_returns(raw, t_star, window_days):
    log_ret = np.log(raw / raw.shift(1)).dropna()
    pre  = log_ret[log_ret.index < t_star].tail(window_days)
    post = log_ret[log_ret.index >= t_star].head(window_days)

    if len(pre) < 30 or len(post) < 30:
        raise ValueError(
            f"Not enough data around the event date. "
            f"Pre={len(pre)} days, Post={len(post)} days."
        )

    print(f"Pre-inclusion:  {len(pre)} days  ({pre.index[0].date()} → {pre.index[-1].date()})")
    print(f"Post-inclusion: {len(post)} days ({post.index[0].date()} → {post.index[-1].date()})")
    return pre, post


def estimate_gbm_params(log_ret_series):
    mu_daily    = log_ret_series.mean()
    sigma_daily = log_ret_series.std()
    mu    = mu_daily * 252 + 0.5 * (sigma_daily ** 2) * 252
    sigma = sigma_daily * np.sqrt(252)
    return float(mu), float(sigma)


def estimate_correlation(ret_a, ret_b):
    return float(np.corrcoef(ret_a, ret_b)[0, 1])


def estimate_beta(stock_ret, etf_ret):
    stock_ret = np.asarray(stock_ret, dtype=float)
    etf_ret = np.asarray(etf_ret, dtype=float)

    mask = np.isfinite(stock_ret) & np.isfinite(etf_ret)
    stock_ret = stock_ret[mask]
    etf_ret = etf_ret[mask]

    if len(stock_ret) < 2:
        return np.nan, np.nan

    X = sm.add_constant(etf_ret)
    result = sm.OLS(stock_ret, X).fit()

    return float(result.params[1]), float(result.rsquared)


def chow_test(pre_x, pre_y, post_x, post_y):
    def rss(x, y):
        X = sm.add_constant(x)
        return sm.OLS(y, X).fit().ssr

    pre_x, pre_y   = np.asarray(pre_x), np.asarray(pre_y)
    post_x, post_y = np.asarray(post_x), np.asarray(post_y)

    full_x = np.concatenate([pre_x, post_x])
    full_y = np.concatenate([pre_y, post_y])

    rss_full = rss(full_x, full_y)
    rss_pre  = rss(pre_x, pre_y)
    rss_post = rss(post_x, post_y)

    k = 2
    n = len(full_x)
    denominator_df = n - 2 * k

    if denominator_df <= 0:
        raise ValueError("Not enough observations for Chow test.")

    F = ((rss_full - rss_pre - rss_post) / k) / ((rss_pre + rss_post) / denominator_df)
    p = 1 - stats.f.cdf(F, k, denominator_df)
    return float(F), float(p)


def cholesky_corr(rho):
    rho = float(np.clip(rho, -0.9999, 0.9999))
    return np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))


def simulate_gbm_phase(Z, mu, sigma, S_init, n_steps):
    drift     = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(drift + diffusion, axis=1)

    start = np.full((Z.shape[0], 1), float(S_init)) if np.isscalar(S_init) \
            else np.asarray(S_init).reshape(-1, 1)

    return start * np.exp(np.hstack([np.zeros((Z.shape[0], 1)), log_paths]))


def run_simulation(pre, post, raw, t_star, rho_pre, rho_post,
                   mu_etf_pre, sigma_etf_pre, mu_etf_post, sigma_etf_post,
                   mu_stock_pre, sigma_stock_pre, mu_stock_post, sigma_stock_post,
                   n_sims):
    n_pre  = len(pre)
    n_post = len(post)

    pre_price_mask = raw.index < t_star
    if pre_price_mask.sum() == 0:
        raise ValueError("No raw prices found before inclusion date.")

    S0_stock = float(raw.loc[pre_price_mask, "Stock"].iloc[-1])
    S0_etf   = float(raw.loc[pre_price_mask, "ETF"].iloc[-1])

    L_pre     = cholesky_corr(rho_pre)
    Z_pre_cor = np.random.standard_normal((n_sims, n_pre, 2)) @ L_pre.T

    paths_etf_pre   = simulate_gbm_phase(Z_pre_cor[:, :, 0], mu_etf_pre,   sigma_etf_pre,   S0_etf,   n_pre)
    paths_stock_pre = simulate_gbm_phase(Z_pre_cor[:, :, 1], mu_stock_pre, sigma_stock_pre, S0_stock, n_pre)

    L_post     = cholesky_corr(rho_post)
    Z_post_cor = np.random.standard_normal((n_sims, n_post, 2)) @ L_post.T

    paths_etf_post   = simulate_gbm_phase(Z_post_cor[:, :, 0], mu_etf_post,   sigma_etf_post,   paths_etf_pre[:, -1],   n_post)
    paths_stock_post = simulate_gbm_phase(Z_post_cor[:, :, 1], mu_stock_post, sigma_stock_post, paths_stock_pre[:, -1], n_post)

    paths_etf   = np.hstack([paths_etf_pre,   paths_etf_post[:, 1:]])
    paths_stock = np.hstack([paths_stock_pre, paths_stock_post[:, 1:]])

    return paths_etf, paths_stock, n_pre


def realised_corr(paths_a, paths_b, n_pre_steps):
    ret_a = np.diff(np.log(paths_a), axis=1)
    ret_b = np.diff(np.log(paths_b), axis=1)

    corr_pre_vals, corr_post_vals = [], []
    for i in range(paths_a.shape[0]):
        corr_pre_vals.append(np.corrcoef(ret_a[i, :n_pre_steps],  ret_b[i, :n_pre_steps])[0, 1])
        corr_post_vals.append(np.corrcoef(ret_a[i, n_pre_steps:], ret_b[i, n_pre_steps:])[0, 1])

    return float(np.mean(corr_pre_vals)), float(np.mean(corr_post_vals))


def compute_simulated_phase_metrics(paths_stock, paths_etf, n_pre_steps):
    """
    For each simulated path, compute the same metrics as in the main table,
    separately for the pre and post phase.

    Returns:
        metrics_pre, metrics_post : dict[str, np.ndarray]
    """
    ret_stock = np.diff(np.log(paths_stock), axis=1)
    ret_etf   = np.diff(np.log(paths_etf), axis=1)

    stock_pre  = ret_stock[:, :n_pre_steps]
    stock_post = ret_stock[:, n_pre_steps:]

    etf_pre  = ret_etf[:, :n_pre_steps]
    etf_post = ret_etf[:, n_pre_steps:]

    def compute_for_phase(stock_ret_mat, etf_ret_mat):
        n_sims = stock_ret_mat.shape[0]

        stock_mu = np.zeros(n_sims)
        stock_sigma = np.zeros(n_sims)
        etf_mu = np.zeros(n_sims)
        etf_sigma = np.zeros(n_sims)
        corr = np.zeros(n_sims)
        beta = np.zeros(n_sims)
        r2 = np.zeros(n_sims)

        for i in range(n_sims):
            s = stock_ret_mat[i]
            e = etf_ret_mat[i]

            stock_mu[i], stock_sigma[i] = estimate_gbm_params(pd.Series(s))
            etf_mu[i], etf_sigma[i]     = estimate_gbm_params(pd.Series(e))
            corr[i]                     = estimate_correlation(s, e)
            beta[i], r2[i]              = estimate_beta(s, e)

        return {
            "Stock mu (ann.)": stock_mu,
            "Stock sigma (ann.)": stock_sigma,
            "ETF mu (ann.)": etf_mu,
            "ETF sigma (ann.)": etf_sigma,
            "Correlation w/ ETF": corr,
            "Beta w/ ETF": beta,
            "R² w/ ETF": r2,
        }

    metrics_pre  = compute_for_phase(stock_pre, etf_pre)
    metrics_post = compute_for_phase(stock_post, etf_post)

    return metrics_pre, metrics_post


def compute_percentile(real_value, simulated_values):
    simulated_values = np.asarray(simulated_values, dtype=float)
    simulated_values = simulated_values[np.isfinite(simulated_values)]

    if len(simulated_values) == 0 or not np.isfinite(real_value):
        return np.nan

    return float((simulated_values < real_value).mean() * 100)


def compute_empirical_metrics(pre, post):
    metrics_pre = {}
    metrics_post = {}

    mu_stock_pre, sigma_stock_pre = estimate_gbm_params(pre["Stock"])
    mu_stock_post, sigma_stock_post = estimate_gbm_params(post["Stock"])

    mu_etf_pre, sigma_etf_pre = estimate_gbm_params(pre["ETF"])
    mu_etf_post, sigma_etf_post = estimate_gbm_params(post["ETF"])

    rho_pre = estimate_correlation(pre["Stock"], pre["ETF"])
    rho_post = estimate_correlation(post["Stock"], post["ETF"])

    beta_pre, r2_pre = estimate_beta(pre["Stock"], pre["ETF"])
    beta_post, r2_post = estimate_beta(post["Stock"], post["ETF"])

    metrics_pre["Stock mu (ann.)"] = mu_stock_pre
    metrics_post["Stock mu (ann.)"] = mu_stock_post

    metrics_pre["Stock sigma (ann.)"] = sigma_stock_pre
    metrics_post["Stock sigma (ann.)"] = sigma_stock_post

    metrics_pre["ETF mu (ann.)"] = mu_etf_pre
    metrics_post["ETF mu (ann.)"] = mu_etf_post

    metrics_pre["ETF sigma (ann.)"] = sigma_etf_pre
    metrics_post["ETF sigma (ann.)"] = sigma_etf_post

    metrics_pre["Correlation w/ ETF"] = rho_pre
    metrics_post["Correlation w/ ETF"] = rho_post

    metrics_pre["Beta w/ ETF"] = beta_pre
    metrics_post["Beta w/ ETF"] = beta_post

    metrics_pre["R² w/ ETF"] = r2_pre
    metrics_post["R² w/ ETF"] = r2_post

    return metrics_pre, metrics_post


def compare_empirical_to_simulated(emp_pre, emp_post, sim_pre, sim_post):
    print("\nEmpirical vs Simulated Percentiles:")
    print(f"{'─'*70}")
    print(f"{'Metric':<26}{'Pre %ile':>12}{'Post %ile':>14}")
    print(f"{'─'*70}")

    for metric in emp_pre.keys():
        p_pre = compute_percentile(emp_pre[metric], sim_pre[metric])
        p_post = compute_percentile(emp_post[metric], sim_post[metric])

        print(f"{metric:<26}{p_pre:>12.1f}{p_post:>14.1f}")

    print(f"{'─'*70}")


def plot_metric_histograms(metrics_pre, metrics_post, real_pre, real_post):
    """
    Plot histograms of simulated metric distributions for pre vs post,
    and overlay the empirical pre/post values.
    """
    metric_names = list(metrics_pre.keys())

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()

    for idx, name in enumerate(metric_names):
        ax = axes[idx]

        pre_vals = np.asarray(metrics_pre[name], dtype=float)
        post_vals = np.asarray(metrics_post[name], dtype=float)

        pre_vals = pre_vals[np.isfinite(pre_vals)]
        post_vals = post_vals[np.isfinite(post_vals)]

        combined = np.concatenate([pre_vals, post_vals])

        if len(combined) == 0:
            ax.set_title(name, fontsize=11)
            ax.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue

        bins = np.histogram_bin_edges(combined, bins=25)

        ax.hist(pre_vals, bins=bins, alpha=0.55, density=False,
                color="#534AB7", label="Simulated pre")
        ax.hist(post_vals, bins=bins, alpha=0.55, density=False,
                color="#1D9E75", label="Simulated post")

        ax.axvline(pre_vals.mean(), color="#534AB7", linestyle="--", linewidth=1.5, label="Mean simulated pre")
        ax.axvline(post_vals.mean(), color="#1D9E75", linestyle="--", linewidth=1.5, label="Mean simulated post")

        if np.isfinite(real_pre[name]):
            ax.axvline(real_pre[name], color="black", linestyle="-", linewidth=2, label="Empirical pre")
        if np.isfinite(real_post[name]):
            ax.axvline(real_post[name], color="red", linestyle="-", linewidth=2, label="Empirical post")

        ax.set_title(name, fontsize=11)
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)

    if len(metric_names) < len(axes):
        for j in range(len(metric_names), len(axes)):
            axes[j].axis("off")

    fig.suptitle(
        "Distribution of simulated metrics before vs after inclusion\n"
        "(with empirical pre/post values overlaid)",
        fontsize=14,
        y=0.995
    )

    plt.tight_layout()
    plt.savefig("simulated_metric_histograms.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_results(raw, pre, post, roll_corr, paths_stock, paths_etf,
                 t_star, rho_pre, rho_post, beta_pre, beta_post,
                 r2_pre, r2_post, F_stat, p_val,
                 stock_ticker, etf_ticker, inclusion_date, roll_window, n_sims):

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[2, :])

    # Panel 1: real prices
    base_stock = raw["Stock"].asof(t_star)
    base_etf   = raw["ETF"].asof(t_star)

    if pd.isna(base_stock) or pd.isna(base_etf):
        raise ValueError("Could not find prices at or before the inclusion date for normalization.")

    norm_stock = raw["Stock"] / base_stock * 100
    norm_etf   = raw["ETF"]   / base_etf   * 100
    ymin = min(norm_stock.min(), norm_etf.min()) * 0.95
    ymax = max(norm_stock.max(), norm_etf.max()) * 1.05

    ax1.plot(norm_stock.index, norm_stock, lw=1.5, color="#534AB7", label=stock_ticker)
    ax1.plot(norm_etf.index,   norm_etf,   lw=1.5, color="#1D9E75", label=etf_ticker, alpha=0.8)
    ax1.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label=f"Event ({inclusion_date})")
    ax1.fill_betweenx([ymin, ymax], pre.index[0],  t_star,         alpha=0.04, color="#534AB7", label="Pre window")
    ax1.fill_betweenx([ymin, ymax], t_star,        post.index[-1], alpha=0.04, color="#1D9E75", label="Post window")
    ax1.set_title(f"Real prices — {stock_ticker} vs {etf_ticker} (indexed to 100 at event)", fontsize=11)
    ax1.legend(fontsize=8, ncol=5)

    # Panel 2: rolling correlation
    ax2.plot(roll_corr.index, roll_corr.values, lw=1.5, color="#534AB7")
    ax2.axvline(t_star, color="#D85A30", lw=1.5, ls="--")
    ax2.axhline(rho_pre,  color="#1D9E75", lw=1, ls=":", alpha=0.7, label=f"Mean pre ρ = {rho_pre:.2f}")
    ax2.axhline(rho_post, color="#D85A30", lw=1, ls=":", alpha=0.7, label=f"Mean post ρ = {rho_post:.2f}")
    ax2.set_ylim(-0.2, 1.0)
    ax2.set_title(f"Rolling {roll_window}-day correlation with {etf_ticker}", fontsize=10)
    ax2.legend(fontsize=8)

    # Panel 3: beta bars
    bars = ax3.bar(
        ["Pre-inclusion", "Post-inclusion"],
        [beta_pre, beta_post],
        color=["#AFA9EC", "#534AB7"], width=0.45, edgecolor="white"
    )
    for bar, r2 in zip(bars, [r2_pre, r2_post]):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"R² = {r2:.2f}", ha="center", va="bottom", fontsize=9
        )
    ax3.set_title(f"OLS beta of {stock_ticker} on {etf_ticker}", fontsize=10)
    ax3.set_ylabel("Beta")
    ax3.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.5)

    # Panel 4: simulated fan chart
    sim_dates = pd.DatetimeIndex(
        [pre.index[0] - pd.tseries.offsets.BDay(1)] + list(pre.index) + list(post.index)
    )
    fan_stock = paths_stock / paths_stock[:, [0]] * 100
    fan_etf   = paths_etf   / paths_etf[:,   [0]] * 100

    for i in range(min(80, n_sims)):
        ax4.plot(sim_dates, fan_stock[i], lw=0.4, color="#534AB7", alpha=0.06)

    ax4.plot(sim_dates, np.median(fan_stock, axis=0), lw=2, color="#534AB7", label=f"{stock_ticker} median sim")
    ax4.plot(sim_dates, np.median(fan_etf,   axis=0), lw=2, color="#1D9E75", label=f"{etf_ticker} median sim")
    ax4.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label="Inclusion event")
    ax4.set_title(f"Simulated paths — {n_sims} Monte Carlo paths (indexed to 100)", fontsize=10)
    ax4.legend(fontsize=9)

    plt.suptitle(
        f"Index inclusion event study: {stock_ticker} vs {etf_ticker}\n"
        f"Chow test: F={F_stat:.2f}, p={p_val:.4f} | "
        f"ρ: {rho_pre:.2f} → {rho_post:.2f} | "
        f"β: {beta_pre:.2f} → {beta_post:.2f}",
        fontsize=12, y=1.01
    )

    plt.savefig("inclusion_event_study.png", dpi=150, bbox_inches="tight")
    plt.show()


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
def main():
    # 1. Data
    raw, t_star = download_data(STOCK_TICKER, ETF_TICKER, INCLUSION_DATE, WINDOW_DAYS)
    pre, post   = split_log_returns(raw, t_star, WINDOW_DAYS)

    # 2. Parameter estimation
    mu_etf_pre,   sigma_etf_pre   = estimate_gbm_params(pre["ETF"])
    mu_etf_post,  sigma_etf_post  = estimate_gbm_params(post["ETF"])
    mu_stock_pre, sigma_stock_pre = estimate_gbm_params(pre["Stock"])
    mu_stock_post, sigma_stock_post = estimate_gbm_params(post["Stock"])

    rho_pre  = estimate_correlation(pre["Stock"],  pre["ETF"])
    rho_post = estimate_correlation(post["Stock"], post["ETF"])

    beta_pre,  r2_pre  = estimate_beta(pre["Stock"],  pre["ETF"])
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

    # 3. Chow test
    F_stat, p_val = chow_test(
        pre["ETF"].values, pre["Stock"].values,
        post["ETF"].values, post["Stock"].values
    )
    print("\nChow structural break test at inclusion date:")
    print(f"  F = {F_stat:.3f}, p = {p_val:.4f} "
          f"{'*** significant' if p_val < 0.05 else '(not significant)'}")

    # 4. Simulation
    paths_etf, paths_stock, n_pre = run_simulation(
        pre, post, raw, t_star,
        rho_pre, rho_post,
        mu_etf_pre,   sigma_etf_pre,   mu_etf_post,   sigma_etf_post,
        mu_stock_pre, sigma_stock_pre, mu_stock_post, sigma_stock_post,
        N_SIMS
    )

    rc_pre, rc_post = realised_corr(paths_stock, paths_etf, n_pre)
    print("\nSimulated realized correlations:")
    print(f"  Phase 1 (target {rho_pre:.2f}): {rc_pre:.3f}")
    print(f"  Phase 2 (target {rho_post:.2f}): {rc_post:.3f}")

    # 5. Simulated metric distributions
    sim_metrics_pre, sim_metrics_post = compute_simulated_phase_metrics(
        paths_stock, paths_etf, n_pre
    )

    print("\nSimulated metric means across all paths:")
    print(f"{'─'*56}")
    print(f"{'Metric':<26}{'Pre-sim mean':>14}{'Post-sim mean':>16}")
    print(f"{'─'*56}")
    for metric_name in sim_metrics_pre.keys():
        print(
            f"{metric_name:<26}"
            f"{np.nanmean(sim_metrics_pre[metric_name]):>14.3f}"
            f"{np.nanmean(sim_metrics_post[metric_name]):>16.3f}"
        )
    print(f"{'─'*56}")

    # 6. Empirical metrics and percentile comparison
    emp_metrics_pre, emp_metrics_post = compute_empirical_metrics(pre, post)
    compare_empirical_to_simulated(
        emp_metrics_pre, emp_metrics_post,
        sim_metrics_pre, sim_metrics_post
    )

    # 7. Rolling correlation
    full_ret  = pd.concat([pre, post]).sort_index()
    roll_corr = full_ret["Stock"].rolling(ROLL_WINDOW).corr(full_ret["ETF"])

    # 8. Histogram plot
    plot_metric_histograms(
        sim_metrics_pre, sim_metrics_post,
        emp_metrics_pre, emp_metrics_post
    )

    # 9. Main event-study plot
    plot_results(
        raw, pre, post, roll_corr, paths_stock, paths_etf,
        t_star, rho_pre, rho_post, beta_pre, beta_post,
        r2_pre, r2_post, F_stat, p_val,
        STOCK_TICKER, ETF_TICKER, INCLUSION_DATE, ROLL_WINDOW, N_SIMS
    )


if __name__ == "__main__":
    main()