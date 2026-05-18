from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def simulate_gbm_from_returns(
    log_returns: np.ndarray,
    s0: float = 100.0,
) -> np.ndarray:
    """
    Converts simulated log returns into a GBM price path.

    Returns:
        prices: np.ndarray of shape (n_steps + 1,)
    """
    log_prices = np.cumsum(log_returns)
    # Convert cumulative log returns into prices :
    return s0 * np.exp(np.concatenate([[0.0], log_prices]))


def generate_correlated_stock_returns(
    etf_shocks: np.ndarray,
    rho: float,
    mu: float,
    sigma: float,
    dt: float,
) -> np.ndarray:
    """
    Generate one stock return series correlated with ETF shocks by rho.

    Formula:
        Z_stock = rho * Z_etf + sqrt(1-rho^2) * Z_independent

    This is equivalent to generating a two-variable correlated normal system.
    """
    rho = float(np.clip(rho, -0.9999, 0.9999))

    independent_shocks = np.random.standard_normal(len(etf_shocks))

    # create a new random shock whose corr. with etf is aprx. equal to rho:
    stock_shocks = (
        rho * etf_shocks
        + np.sqrt(1.0 - rho**2) * independent_shocks
    )

    # Conver the shocks into GBM log returns
    stock_returns = (
        (mu - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * stock_shocks
    )

    return stock_returns


def run_synthetic_correlation_experiment(
    n_stocks: int = 100,
    n_days: int = 504,
    event_day: int | None = None,
    mu: float = 0.08,
    sigma: float = 0.20,
    rho_pre: float = 0.0,
    rho_post: float = 0.4,
    dt: float = 1 / 252,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Synthetic GBM experiment.

    One ETF/index path is simulated.
    Then n_stocks synthetic stocks are simulated.

    Before the artificial event:
        stock-ETF correlation = rho_pre

    After the artificial event:
        stock-ETF correlation = rho_post

    Returns:
        DataFrame with rho_pre_realized, rho_post_realized, delta_rho.
    """
    np.random.seed(seed)

    if event_day is None:
        event_day = n_days // 2

    if not 0 < event_day < n_days:
        raise ValueError("event_day must be between 0 and n_days.")

    #  Simulate ETF shocks and ETF returns:
    etf_shocks = np.random.standard_normal(n_days)

    # Convert the shocks into ETF returns using GBM:
    etf_returns = (
        (mu - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * etf_shocks
    )

    # Optional ETF price path, useful for plotting/debugging later
    # etf_prices = simulate_gbm_from_returns(etf_returns, s0=100.0)

    results = []

    #  Simulate synthetic stocks
    for stock_id in range(n_stocks):
        stock_returns_pre = generate_correlated_stock_returns(
            etf_shocks=etf_shocks[:event_day],
            rho=rho_pre,
            mu=mu,
            sigma=sigma,
            dt=dt,
        )

        stock_returns_post = generate_correlated_stock_returns(
            etf_shocks=etf_shocks[event_day:],
            rho=rho_post,
            mu=mu,
            sigma=sigma,
            dt=dt,
        )

        stock_returns = np.concatenate([
            stock_returns_pre,
            stock_returns_post
        ])

        # might be useful for showing the random stock paths.
        # stock_prices = simulate_gbm_from_returns(stock_returns, s0=100.0)

        realized_rho_pre = np.corrcoef(
            stock_returns[:event_day],
            etf_returns[:event_day]
        )[0, 1]

        realized_rho_post = np.corrcoef(
            stock_returns[event_day:],
            etf_returns[event_day:]
        )[0, 1]

        beta_pre_realized = estimate_synthetic_beta(
            stock_returns[:event_day],
            etf_returns[:event_day]
        )

        beta_post_realized = estimate_synthetic_beta(
            stock_returns[event_day:],
            etf_returns[event_day:]
        )

        results.append({
            "stock_id": stock_id,
            "rho_pre_target": rho_pre,
            "rho_post_target": rho_post,
            "rho_pre_realized": realized_rho_pre,
            "rho_post_realized": realized_rho_post,
            "delta_rho": realized_rho_post - realized_rho_pre,
            "beta_pre_realized": beta_pre_realized,
            "beta_post_realized": beta_post_realized,
            "delta_beta": beta_post_realized - beta_pre_realized,
        })

    return pd.DataFrame(results)

def estimate_synthetic_beta(stock_returns: np.ndarray, etf_returns: np.ndarray) -> float:
    """
    Estimate beta of synthetic stock returns relative to ETF returns.

    beta = Cov(stock, ETF) / Var(ETF)
    """
    stock_returns = np.asarray(stock_returns, dtype=float)
    etf_returns = np.asarray(etf_returns, dtype=float)

    mask = np.isfinite(stock_returns) & np.isfinite(etf_returns)
    stock_returns = stock_returns[mask]
    etf_returns = etf_returns[mask]

    if len(stock_returns) < 2:
        return np.nan

    etf_variance = np.var(etf_returns, ddof=1)

    if etf_variance == 0:
        return np.nan

    covariance = np.cov(stock_returns, etf_returns, ddof=1)[0, 1]

    return float(covariance / etf_variance)

def plot_synthetic_delta_rho_histogram(
    df_results: pd.DataFrame,
    rho_pre: float,
    rho_post: float,
    output_name: str,
    output_dir: str = "diagrams/synthetic_gbm",
):
    """
    Plot histogram of synthetic delta rho values.
    """
    output_path = Path(output_dir) / f"{output_name}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vals = df_results["delta_rho"].dropna()
    delta_rho_mean = vals.mean()
    delta_rho_std = vals.std()
    delta_rho_var = vals.var(ddof=1)

    plt.figure(figsize=(8, 5))

    plt.hist(vals, bins=20, alpha=0.75)
    plt.axvline(0, linestyle="--", linewidth=1.5, label="No change")
    plt.axvline(delta_rho_mean, linestyle="-", linewidth=2, label="Mean Δρ")
    plt.axvline(
        rho_post - rho_pre,
        linestyle=":",
        linewidth=2,
        label=f"Target Δρ = {rho_post - rho_pre:.2f}"
    )
    plt.axvspan(
        delta_rho_mean - delta_rho_std,
        delta_rho_mean + delta_rho_std,
        alpha=0.2,
        label = "Mean ± 1 std"
    )

    stats_text = (
        f"Mean Δρ = {delta_rho_mean:.4f}\n"
        f"Var Δρ = {delta_rho_var:.4f}\n"
        f"Std Δρ = {delta_rho_std:.4f}\n"
    )

    plt.text(
        0.05,
        0.95,
        stats_text,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.2)
    )

    plt.title(
        f"Synthetic GBM Δρ distribution\n"
        f"ρ_pre={rho_pre:.2f}, ρ_post={rho_post:.2f}"
    )
    plt.xlabel("Δρ = realized ρ_post - realized ρ_pre")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_synthetic_pre_post_rho_histograms(
    df_results: pd.DataFrame,
    rho_pre: float,
    rho_post: float,
    output_name: str,
    output_dir: str = "diagrams/synthetic_gbm",
):
    """
    Plot pre/post realized correlation histograms.
    """
    output_path = Path(output_dir) / f"{output_name}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pre_vals = df_results["rho_pre_realized"].dropna()
    post_vals = df_results["rho_post_realized"].dropna()

    combined = np.concatenate([pre_vals.values, post_vals.values])
    bins = np.histogram_bin_edges(combined, bins=20)

    plt.figure(figsize=(8, 5))

    plt.hist(pre_vals, bins=bins, alpha=0.60, label="Realized pre correlation")
    plt.hist(post_vals, bins=bins, alpha=0.60, label="Realized post correlation")

    plt.axvline(rho_pre, linestyle="--", linewidth=1.5, label=f"Target pre ρ={rho_pre:.2f}")
    plt.axvline(rho_post, linestyle=":", linewidth=2, label=f"Target post ρ={rho_post:.2f}")

    plt.title(
        f"Synthetic GBM realized correlations\n"
        f"ρ_pre={rho_pre:.2f}, ρ_post={rho_post:.2f}"
    )
    plt.xlabel("Realized stock-ETF correlation")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_synthetic_delta_beta_histogram(
    df_results: pd.DataFrame,
    output_name: str,
    output_dir: str = "diagrams/synthetic_gbm",
):
    """
    Plot histogram of synthetic delta beta values.

    Requires df_results to contain:
        beta_pre_realized
        beta_post_realized
        delta_beta
    """
    output_path = Path(output_dir) / f"{output_name}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vals = df_results["delta_beta"].dropna()

    beta_mean = vals.mean()
    beta_variance = vals.var(ddof=1)
    beta_std = vals.std(ddof=1)

    plt.figure(figsize=(8, 5))

    plt.hist(vals, bins=20, alpha=0.75)

    plt.axvline(0, linestyle="--", linewidth=1.5, label="No change")
    plt.axvline(beta_mean, linestyle="-", linewidth=2, label="Mean Δβ")

    plt.axvspan(
        beta_mean - beta_std,
        beta_mean + beta_std,
        alpha=0.15,
        label="Mean ± 1 std"
    )

    stats_text = (
        f"Mean Δβ = {beta_mean:.4f}\n"
        f"Var(Δβ) = {beta_variance:.4f}\n"
        f"Std(Δβ) = {beta_std:.4f}"
    )

    plt.text(
        0.05,
        0.95,
        stats_text,
        transform=plt.gca().transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.2)
    )

    plt.title("Synthetic GBM Δβ distribution")
    plt.xlabel("Δβ = realized β_post - realized β_pre")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()