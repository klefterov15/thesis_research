import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from hashlib import sha256

global_arr = ['ACN', 'MSFT', 'DIS', 'V', 'NVDA', 'PEP', 'AAPL', 'GOOGL',
              'VOT', 'DGRO', 'SPHD', 'VWO', 'VEA', 'VCLT', 'SPLB', 'IGLB']

STOCK_TICKERS = ['ACN', 'MSFT', 'DIS', 'V', 'NVDA', 'PEP', 'AAPL', 'GOOGL']
ETF_TICKERS   = ['VOT']

def create_file_name(asset_arr: list) -> str:
    if not asset_arr:
        raise ValueError('You have provided an empty list of tickers')
    return sha256(''.join(asset_arr).encode('utf-8')).hexdigest()


def get_prices_and_returns(file_name: str):
    """
    Fetches data for a given list of funds from yfinance and returns a pandas DataFrame
    :param file_name: String
    :return: PD DataFrame
    """

    # Download tickers

    try:
        # If it is created then directly read it.
        coll = pd.read_pickle(file_name)
        print("File found and loaded successfully!")

    except FileNotFoundError:
        print("File does not exist, creating a new one.")
        coll = yf.download(global_arr, start="2024-10-01", end="2025-10-01")
        coll.to_pickle(file_name)

    # Should use Adj Close as yfinance advises you to do so !
    price_close = coll['Close']

    # Drop tickers with too many missing values
    price_close = price_close.dropna(thresh=int(0.9 * len(price_close)), axis=1)
    returns = price_close.pct_change().dropna()

    return price_close, returns


def corr_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def simulate_gbm(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    n_days: int = 252,
    n_simulations: int = 1000,
    dt: float = 1/252
) -> dict:
    """
    Simulate correlated GBM paths for all assets.

    Returns a dict of {ticker: array of shape (n_simulations, n_days+1)}
    """
    tickers = prices.columns.tolist()
    n_assets = len(tickers)

    # --- Calibrate mu and sigma from historical data (annualised) ---
    mu = returns.mean() * 252          # annualised mean return
    sigma = returns.std() * np.sqrt(252)  # annualised volatility

    # --- Cholesky decomposition of correlation matrix ---
    corr = returns.corr()

    # Ensure matrix is positive semi-definite (fix numerical issues)
    corr_values = corr.values
    corr_values = (corr_values + corr_values.T) / 2  # symmetrise
    np.fill_diagonal(corr_values, 1.0)
    L = np.linalg.cholesky(corr_values)              # lower triangular

    # --- Run simulations ---
    S0 = prices.iloc[-1].values   # start from last known price

    # Shape: (n_simulations, n_days+1, n_assets)
    paths = np.zeros((n_simulations, n_days + 1, n_assets))
    paths[:, 0, :] = S0

    drift = (mu.values - 0.5 * sigma.values**2) * dt

    for t in range(1, n_days + 1):
        # Independent standard normals: (n_simulations, n_assets)
        eps = np.random.standard_normal((n_simulations, n_assets))
        # Correlate them using Cholesky factor
        correlated_eps = eps @ L.T
        shock = sigma.values * np.sqrt(dt) * correlated_eps
        paths[:, t, :] = paths[:, t-1, :] * np.exp(drift + shock)

    return {ticker: paths[:, :, i] for i, ticker in enumerate(tickers)}


def plot_gbm(simulated_paths: dict, n_paths_to_plot: int = 100):
    """Plot a subset of simulation paths with mean and confidence intervals."""
    tickers = list(simulated_paths.keys())
    n_assets = len(tickers)
    ncols = 4
    nrows = int(np.ceil(n_assets / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, nrows * 4))
    axes = axes.flatten()

    for i, ticker in enumerate(tickers):
        paths = simulated_paths[ticker]   # (n_simulations, n_days+1)
        ax = axes[i]

        # Plot sample paths
        ax.plot(paths[:n_paths_to_plot].T, alpha=0.1, color='steelblue', linewidth=0.5)

        # Mean path
        mean_path = paths.mean(axis=0)
        ax.plot(mean_path, color='red', linewidth=2, label='Mean')

        # 5th and 95th percentile bands
        p5  = np.percentile(paths, 5,  axis=0)
        p95 = np.percentile(paths, 95, axis=0)
        ax.fill_between(range(len(mean_path)), p5, p95, alpha=0.2,
                        color='orange', label='5–95th pct')

        ax.set_title(ticker)
        ax.set_xlabel('Days')
        ax.set_ylabel('Price')
        ax.legend(fontsize=7)

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Correlated GBM Simulations (1 Year, 1000 paths)', fontsize=14)
    plt.tight_layout()
    plt.show()


def rolling_correlation (result : pd.DataFrame,
                         window: tuple[int, ...] = (21, 63, 126),
                         pair = None) ->  dict[str, dict[int, pd.Series]]:
    from itertools import combinations
    tickers = result.columns.tolist()

    if pair is None:
        sample_subset = tickers[:6]
        pair = list(combinations(sample_subset, 2))

    for a,b in pair :
        if a not in tickers:
            raise ValueError(f"Ticker {a} not found")
        if b not in tickers:
            raise ValueError(f"Ticker {b} not found")

    # calculate prices:

    final = {}
    for a, b in pair :
        key = f"{a}-{b}"
        final[key] = {}
        for w in window:
            final[key][w] = result[a].rolling(window=w).corr(result[b])

    return final

def plot_rolling_correlation(
    rolling_corrs: dict[str, dict[int, pd.Series]],
    windows: tuple[int, int, int] = (21, 63, 126),
    window_labels: dict[int, str] | None = None
):
    """
    Plot rolling correlations for each pair across all three windows.

    Parameters
    ----------
    rolling_corrs  : output of rolling_correlation()
    windows        : must match the windows used in rolling_correlation()
    window_labels  : optional display names e.g. {21: '1M', 63: '3M', 126: '6M'}
    """
    if window_labels is None:
        window_labels = {w: f"{w}d" for w in windows}

    colors = {windows[0]: '#e74c3c', windows[1]: '#2ecc71', windows[2]: '#3498db'}

    pairs = list(rolling_corrs.keys())
    n_pairs = len(pairs)
    ncols = 2
    nrows = int(np.ceil(n_pairs / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4), sharey=True)
    axes = axes.flatten() if n_pairs > 1 else [axes]

    for i, pair in enumerate(pairs):
        ax = axes[i]
        for w in windows:
            series = rolling_corrs[pair][w]
            ax.plot(series.index, series,
                    label=window_labels[w],
                    color=colors[w],
                    linewidth=1.2,
                    alpha=0.85)

        ax.axhline(0,  color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        ax.axhline(0.5,  color='grey', linewidth=0.6, linestyle=':', alpha=0.5)
        ax.axhline(-0.5, color='grey', linewidth=0.6, linestyle=':', alpha=0.5)
        ax.set_title(pair.replace('_', ' / '), fontsize=11)
        ax.set_xlabel('Date')
        ax.set_ylabel('Correlation')
        ax.set_ylim(-1.1, 1.1)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Rolling Pairwise Correlations', fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()


def find_most_correlated_etfs(
    returns: pd.DataFrame,
    stock_tickers: list[str],
    etf_tickers: list[str]
) -> dict[str, tuple[str, float]]:
    """
    For each stock, find the ETF with the highest historical return correlation.

    Returns
    -------
    dict:
        {
            'AAPL': ('VOT', 0.74),
            'MSFT': ('DGRO', 0.69),
            ...
        }
    """
    missing_stocks = [t for t in stock_tickers if t not in returns.columns]
    missing_etfs = [t for t in etf_tickers if t not in returns.columns]

    if missing_stocks:
        raise ValueError(f"Missing stock tickers in returns: {missing_stocks}")
    if missing_etfs:
        raise ValueError(f"Missing ETF tickers in returns: {missing_etfs}")

    stock_etf_corr = returns[stock_tickers].corrwith(returns[etf_tickers], axis=0)  # not what we want directly

    result = {}
    full_corr = returns[stock_tickers + etf_tickers].corr()

    for stock in stock_tickers:
        corr_slice = full_corr.loc[stock, etf_tickers]
        best_etf = corr_slice.idxmax()
        best_corr = corr_slice.max()
        result[stock] = (best_etf, best_corr)

    return result


def plot_stock_vs_etf_gbm(
    simulated_paths: dict[str, np.ndarray],
    stock_to_etf: dict[str, tuple[str, float]],
    n_paths_to_plot: int = 100
):
    """
    Plot each stock together with its most correlated ETF using GBM simulations.

    Parameters
    ----------
    simulated_paths : dict
        Output of simulate_gbm(), {ticker: array (n_simulations, n_days+1)}
    stock_to_etf : dict
        Output of find_most_correlated_etfs(),
        e.g. {'AAPL': ('VOT', 0.73)}
    n_paths_to_plot : int
        Number of sample simulation paths to draw for each series.
    """
    n_pairs = len(stock_to_etf)
    ncols = 2
    nrows = int(np.ceil(n_pairs / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 5), sharex=True)
    axes = np.array(axes).flatten() if n_pairs > 1 else [axes]

    for i, (stock, (etf, hist_corr)) in enumerate(stock_to_etf.items()):
        ax = axes[i]

        stock_paths = simulated_paths[stock]   # shape: (n_simulations, n_days+1)
        etf_paths = simulated_paths[etf]

        # Plot a subset of sample paths
        ax.plot(
            stock_paths[:n_paths_to_plot].T,
            alpha=0.06,
            linewidth=0.6,
            color='tab:blue'
        )
        ax.plot(
            etf_paths[:n_paths_to_plot].T,
            alpha=0.06,
            linewidth=0.6,
            color='tab:orange'
        )

        # Mean paths
        stock_mean = stock_paths.mean(axis=0)
        etf_mean = etf_paths.mean(axis=0)

        ax.plot(stock_mean, linewidth=2.2, color='tab:blue', label=f'{stock} mean')
        ax.plot(etf_mean, linewidth=2.2, color='tab:orange', label=f'{etf} mean')

        # Confidence bands
        stock_p5 = np.percentile(stock_paths, 5, axis=0)
        stock_p95 = np.percentile(stock_paths, 95, axis=0)

        etf_p5 = np.percentile(etf_paths, 5, axis=0)
        etf_p95 = np.percentile(etf_paths, 95, axis=0)

        ax.fill_between(
            range(len(stock_mean)),
            stock_p5, stock_p95,
            alpha=0.12,
            color='tab:blue'
        )
        ax.fill_between(
            range(len(etf_mean)),
            etf_p5, etf_p95,
            alpha=0.12,
            color='tab:orange'
        )

        ax.set_title(f"{stock} vs {etf} | historical corr = {hist_corr:.2f}")
        ax.set_xlabel("Days")
        ax.set_ylabel("Price")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("GBM Comparison: Each Stock vs Its Most Correlated ETF", fontsize=15)
    plt.tight_layout()
    plt.show()

def print_stock_etf_mapping(stock_to_etf: dict[str, tuple[str, float]]):
    print("\n--- Most Correlated ETF for Each Stock ---")
    print(f"{'Stock':<8} {'ETF':<8} {'Corr':>8}")
    print("-" * 26)
    for stock, (etf, corr_val) in stock_to_etf.items():
        print(f"{stock:<8} {etf:<8} {corr_val:>8.3f}")





def main():
    file_name = create_file_name(global_arr)
    prices, returns = get_prices_and_returns(file_name)

    # Correlation heatmap
    corr = corr_matrix(returns)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Asset Return Correlations")
    plt.tight_layout()
    plt.show()

    rolling_corrs = rolling_correlation(
        returns,
        window=(21, 63, 126),
        pair=None
    )
    plot_rolling_correlation(
        rolling_corrs,
        windows=(21, 63, 126),
        window_labels={21: '1 Month', 63: '3 Months', 126: '6 Months'}
    )

    # Find best ETF match for each stock
    stock_to_etf = find_most_correlated_etfs(
        returns=returns,
        stock_tickers=STOCK_TICKERS,
        etf_tickers=ETF_TICKERS
    )
    print_stock_etf_mapping(stock_to_etf)

    # GBM simulation
    np.random.seed(42)
    simulated = simulate_gbm(prices, returns, n_days=252, n_simulations=1000)

    # Original plot for all assets
    plot_gbm(simulated)

    # New comparison plot: each stock vs its corresponding ETF
    plot_stock_vs_etf_gbm(simulated, stock_to_etf, n_paths_to_plot=100)

    # Print summary statistics at the end of the simulation
    print("\n--- Simulation Summary (end of horizon) ---")
    print(f"{'Ticker':<8} {'S0':>10} {'Mean':>10} {'Median':>10} {'5th pct':>10} {'95th pct':>10}")
    print("-" * 55)
    for ticker, paths in simulated.items():
        S0 = paths[:, 0].mean()
        end = paths[:, -1]
        print(f"{ticker:<8} {S0:>10.2f} {end.mean():>10.2f} "
              f"{np.median(end):>10.2f} {np.percentile(end,5):>10.2f} "
              f"{np.percentile(end,95):>10.2f}")

if __name__ == "__main__":
    main()