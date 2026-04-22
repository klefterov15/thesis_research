import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Global variables
TICKER_STOCK = "KKR"
TICKER_ETF = "SPY"

START_DATE = "2023-01-01"
EVENT_DATE = "2024-10-18"
END_DATE = "2025-12-31"

WINDOW_DAYS = 252
t_event = pd.Timestamp(EVENT_DATE)


def fetch_aligned_log_returns(
    ticker_stock: str,
    ticker_etf: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp
) -> pd.DataFrame:
    """
    Download stock and ETF prices, align them on common dates,
    and compute log returns.
    Falls back to separate downloads if joint download fails.
    """

    try:
        raw = yf.download(
            [ticker_stock, ticker_etf],
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if raw is None or raw.empty:
            raise ValueError("Combined yfinance download returned empty data.")

        # Multi-ticker downloads usually come with MultiIndex columns
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" not in raw.columns.get_level_values(0):
                raise ValueError("Combined download does not contain 'Close' level.")
            data = raw["Close"].copy()
        else:
            # Unexpected shape for multi-ticker download
            raise ValueError("Combined download did not return MultiIndex columns.")

        # Keep only requested columns if present
        expected = [ticker_stock, ticker_etf]
        missing = [c for c in expected if c not in data.columns]
        if missing:
            raise ValueError(f"Missing tickers in combined download: {missing}")

        data = data[[ticker_stock, ticker_etf]].rename(columns={
            ticker_stock: "Stock",
            ticker_etf: "ETF"
        })

    except Exception as e:
        print(f"Combined download failed: {e}")
        print("Trying separate downloads...")

        stock = yf.download(
            ticker_stock,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False
        )
        etf = yf.download(
            ticker_etf,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if stock is None or stock.empty:
            raise ValueError(f"Failed to download stock data for {ticker_stock}")
        if etf is None or etf.empty:
            raise ValueError(f"Failed to download ETF data for {ticker_etf}")

        if "Close" not in stock.columns or "Close" not in etf.columns:
            raise ValueError("Separate download missing 'Close' column.")

        data = pd.concat(
            [
                stock["Close"].rename("Stock"),
                etf["Close"].rename("ETF")
            ],
            axis=1
        )

    data = data.dropna()

    if data.empty:
        raise ValueError("No overlapping price data after alignment.")

    log_ret = np.log(data / data.shift(1)).dropna()

    if log_ret.empty:
        raise ValueError("Log-return DataFrame is empty after shift/dropna.")

    return log_ret


def split_pre_post(
    log_ret: pd.DataFrame,
    event_date: pd.Timestamp,
    window_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pre = log_ret[log_ret.index < event_date].tail(window_days)
    post = log_ret[log_ret.index >= event_date].head(window_days)

    if len(pre) == 0 or len(post) == 0:
        raise ValueError(
            f"Not enough data around event date. Pre={len(pre)}, Post={len(post)}"
        )

    return pre, post


def compute_corr(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float]:
    rho_pre = pre["Stock"].corr(pre["ETF"])
    rho_post = post["Stock"].corr(post["ETF"])
    return float(rho_pre), float(rho_post)


def compute_beta_between(stock_returns: pd.Series, etf_returns: pd.Series) -> tuple[float, float]:
    X = sm.add_constant(etf_returns)
    model = sm.OLS(stock_returns, X).fit()
    return float(model.params.iloc[1]), float(model.rsquared)


def create_regression(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float, float, float]:
    beta_pre, r2_pre = compute_beta_between(pre["Stock"], pre["ETF"])
    beta_post, r2_post = compute_beta_between(post["Stock"], post["ETF"])
    return beta_pre, r2_pre, beta_post, r2_post


def compute_volatility(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float]:
    sigma_pre = float(pre["Stock"].std() * np.sqrt(252))
    sigma_post = float(post["Stock"].std() * np.sqrt(252))
    return sigma_pre, sigma_post


def compute_drift(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float]:
    mu_pre = float(pre["Stock"].mean() * 252)
    mu_post = float(post["Stock"].mean() * 252)
    return mu_pre, mu_post


def compute_etf_volatility(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float]:
    sigma_pre = float(pre["ETF"].std() * np.sqrt(252))
    sigma_post = float(post["ETF"].std() * np.sqrt(252))
    return sigma_pre, sigma_post


def compute_etf_drift(pre: pd.DataFrame, post: pd.DataFrame) -> tuple[float, float]:
    mu_pre = float(pre["ETF"].mean() * 252)
    mu_post = float(post["ETF"].mean() * 252)
    return mu_pre, mu_post

def cholesky_corr ( corr_coef : float ) :
    """
    compute the Cholesky decomposition of the correlation coefficient
    :param corr_coef:
    :return: ndarray of shape (n, n)
    """
    # force rho to be a float less than one
    rho = float( np.clip(corr_coef, -0.99999, 0.99999) )
    C = np.array ([[1.0, rho], [rho, 1.0]])

    return np.linalg.cholesky(C)

def simulate_gbm_phase (z : np.ndarray, mu : float, sigma : float, S0, dt : float ) -> np.ndarray:

    increments = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum (increments)

    if np.isscalar(S0):
        start = np.full((z.shape[0], 1), float(S0))
    else:
        start = np.asarray(S0).reshape(-1, 1)

    return start * np.exp(np.hstack([np.zeros((z.shape[0], 1)), log_paths]))

def build_summary_table(pre: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
    rho_pre, rho_post = compute_corr(pre, post)
    beta_pre, r2_pre, beta_post, r2_post = create_regression(pre, post)
    sigma_stock_pre, sigma_stock_post = compute_volatility(pre, post)
    mu_stock_pre, mu_stock_post = compute_drift(pre, post)
    sigma_etf_pre, sigma_etf_post = compute_etf_volatility(pre, post)
    mu_etf_pre, mu_etf_post = compute_etf_drift(pre, post)

    return pd.DataFrame({
        "Metric": [
            "Stock drift (ann.)",
            "Stock volatility (ann.)",
            "ETF drift (ann.)",
            "ETF volatility (ann.)",
            "Correlation with ETF",
            "Beta vs ETF",
            "R² vs ETF",
            "Observations"
        ],
        "Pre-event": [
            mu_stock_pre,
            sigma_stock_pre,
            mu_etf_pre,
            sigma_etf_pre,
            rho_pre,
            beta_pre,
            r2_pre,
            len(pre)
        ],
        "Post-event": [
            mu_stock_post,
            sigma_stock_post,
            mu_etf_post,
            sigma_etf_post,
            rho_post,
            beta_post,
            r2_post,
            len(post)
        ]
    })

def cholesky_corr(rho: float) -> np.ndarray:
    rho = float(np.clip(rho, -0.9999, 0.9999))
    C = np.array([
        [1.0, rho],
        [rho, 1.0]
    ])
    return np.linalg.cholesky(C)


def simulate_gbm_phase(Z: np.ndarray, mu: float, sigma: float, S0, dt: float) -> np.ndarray:
    """
    Z shape: (N_SIMS, n_steps)
    Returns:  (N_SIMS, n_steps + 1)
    """
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(increments, axis=1)

    if np.isscalar(S0):
        start = np.full((Z.shape[0], 1), float(S0))
    else:
        start = np.asarray(S0).reshape(-1, 1)

    return start * np.exp(np.hstack([np.zeros((Z.shape[0], 1)), log_paths]))


def simulate_two_phase_paths(
    S0_stock: float,
    S0_etf: float,
    mu_stock_pre: float,
    sigma_stock_pre: float,
    mu_etf_pre: float,
    sigma_etf_pre: float,
    rho_pre: float,
    mu_stock_post: float,
    sigma_stock_post: float,
    mu_etf_post: float,
    sigma_etf_post: float,
    rho_post: float,
    n_pre: int,
    n_post: int,
    n_sims: int = 500,
    dt: float = 1 / 252,
    seed: int | None = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate stock and ETF price paths in two regimes:
    pre-event and post-event.
    """

    if seed is not None:
        np.random.seed(seed)

    # ----- Phase 1 -----
    Z_pre = np.random.standard_normal((n_sims, n_pre, 2))
    L_pre = cholesky_corr(rho_pre)
    Z_pre_corr = Z_pre @ L_pre.T

    Z_etf_pre = Z_pre_corr[:, :, 0]
    Z_stock_pre = Z_pre_corr[:, :, 1]

    paths_etf_pre = simulate_gbm_phase(
        Z=Z_etf_pre,
        mu=mu_etf_pre,
        sigma=sigma_etf_pre,
        S0=S0_etf,
        dt=dt
    )

    paths_stock_pre = simulate_gbm_phase(
        Z=Z_stock_pre,
        mu=mu_stock_pre,
        sigma=sigma_stock_pre,
        S0=S0_stock,
        dt=dt
    )

    # ----- Phase 2 -----
    Z_post = np.random.standard_normal((n_sims, n_post, 2))
    L_post = cholesky_corr(rho_post)
    Z_post_corr = Z_post @ L_post.T

    Z_etf_post = Z_post_corr[:, :, 0]
    Z_stock_post = Z_post_corr[:, :, 1]

    # each simulation continues from its own end-of-phase-1 price
    S_start_etf = paths_etf_pre[:, -1]
    S_start_stock = paths_stock_pre[:, -1]

    paths_etf_post = simulate_gbm_phase(
        Z=Z_etf_post,
        mu=mu_etf_post,
        sigma=sigma_etf_post,
        S0=S_start_etf,
        dt=dt
    )

    paths_stock_post = simulate_gbm_phase(
        Z=Z_stock_post,
        mu=mu_stock_post,
        sigma=sigma_stock_post,
        S0=S_start_stock,
        dt=dt
    )

    # stitch phases together, dropping duplicate starting point of phase 2
    paths_etf = np.hstack([paths_etf_pre, paths_etf_post[:, 1:]])
    paths_stock = np.hstack([paths_stock_pre, paths_stock_post[:, 1:]])

    return paths_stock, paths_etf

def print_summary_table(summary: pd.DataFrame, decimals: int = 3) -> None:
    print("\n" + "─" * 66)
    print(f"{'Metric':<30}{'Pre-event':>16}{'Post-event':>18}")
    print("─" * 66)

    for _, row in summary.iterrows():
        metric = row["Metric"]
        pre_val = row["Pre-event"]
        post_val = row["Post-event"]

        if metric == "Observations":
            print(f"{metric:<30}{int(pre_val):>16}{int(post_val):>18}")
        else:
            print(f"{metric:<30}{pre_val:>16.{decimals}f}{post_val:>18.{decimals}f}")

    print("─" * 66)


def plot_rolling_correlation(log_ret: pd.DataFrame, event_date: pd.Timestamp, window: int = 60) -> None:
    rolling_corr = log_ret["Stock"].rolling(window).corr(log_ret["ETF"])

    plt.figure(figsize=(10, 5))
    plt.plot(rolling_corr.index, rolling_corr.values, label=f"Rolling {window}-day correlation")
    plt.axvline(event_date, color="red", linestyle="--", label=f"Event date ({event_date.date()})")
    plt.title(f"Rolling correlation: {TICKER_STOCK} vs {TICKER_ETF}")
    plt.xlabel("Date")
    plt.ylabel("Correlation")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    log_ret = fetch_aligned_log_returns(
        ticker_stock=TICKER_STOCK,
        ticker_etf=TICKER_ETF,
        start=START_DATE,
        end=END_DATE
    )

    print("Aligned log-return sample:")
    print(log_ret.head())

    pre, post = split_pre_post(
        log_ret=log_ret,
        event_date=t_event,
        window_days=WINDOW_DAYS
    )

    print(f"\nPre-event:  {len(pre)} rows  ({pre.index[0].date()} → {pre.index[-1].date()})")
    print(f"Post-event: {len(post)} rows ({post.index[0].date()} → {post.index[-1].date()})")

    summary = build_summary_table(pre, post)
    print_summary_table(summary)

    print("\nRaw summary DataFrame:")
    print(summary.round(3).to_string(index=False))

    plot_rolling_correlation(log_ret, t_event, window=60)



if __name__ == "__main__":
    main()