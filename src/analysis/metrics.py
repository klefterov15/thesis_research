import numpy as np
import pandas as pd
import statsmodels.api as sm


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

def compute_empirical_metrics(pre, post):

    metrics_pre = {}
    metrics_post = {}
    metrics_delta = {}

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

    metrics_delta["delta_rho"] = rho_post - rho_pre
    metrics_delta["delta_beta"] = beta_post - beta_pre
    metrics_delta["delta_r2"] = r2_post - r2_pre
    return metrics_pre, metrics_post, metrics_delta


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

def compute_simulated_phase_metrics(paths_stock, paths_etf, n_pre_steps):
    """
    For each simulated path, compute the same metrics as in the main table,
    separately for the pre- and post- phase.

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

def realised_corr(paths_a, paths_b, n_pre_steps):
    ret_a = np.diff(np.log(paths_a), axis=1)
    ret_b = np.diff(np.log(paths_b), axis=1)

    corr_pre_vals, corr_post_vals = [], []
    for i in range(paths_a.shape[0]):
        corr_pre_vals.append(np.corrcoef(ret_a[i, :n_pre_steps],  ret_b[i, :n_pre_steps])[0, 1])
        corr_post_vals.append(np.corrcoef(ret_a[i, n_pre_steps:], ret_b[i, n_pre_steps:])[0, 1])

    return float(np.mean(corr_pre_vals)), float(np.mean(corr_post_vals))

