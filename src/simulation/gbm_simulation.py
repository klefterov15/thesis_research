import numpy as np


def cholesky_corr(rho):
    rho = float(np.clip(rho, -0.9999, 0.9999))
    return np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))

def simulate_gbm_phase(Z, mu, sigma, S_init, dt):
    drift     = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(drift + diffusion, axis=1)

    start = np.full((Z.shape[0], 1), float(S_init)) if np.isscalar(S_init) \
            else np.asarray(S_init).reshape(-1, 1)

    return start * np.exp(np.hstack([np.zeros((Z.shape[0], 1)), log_paths]))

def run_simulation(pre, post, raw, t_star, rho_pre, rho_post,
                   mu_etf_pre, sigma_etf_pre, mu_etf_post, sigma_etf_post,
                   mu_stock_pre, sigma_stock_pre, mu_stock_post, sigma_stock_post,
                   n_sims, dt):
    n_pre  = len(pre)
    n_post = len(post)

    pre_price_mask = raw.index < t_star
    if pre_price_mask.sum() == 0:
        raise ValueError("No raw prices found before inclusion date.")

    S0_stock = float(raw.loc[pre_price_mask, "Stock"].iloc[-1])
    S0_etf   = float(raw.loc[pre_price_mask, "ETF"].iloc[-1])

    L_pre     = cholesky_corr(rho_pre)
    Z_pre_cor = np.random.standard_normal((n_sims, n_pre, 2)) @ L_pre.T

    paths_etf_pre   = simulate_gbm_phase(Z_pre_cor[:, :, 0], mu_etf_pre,   sigma_etf_pre,   S0_etf,   dt)
    paths_stock_pre = simulate_gbm_phase(Z_pre_cor[:, :, 1], mu_stock_pre, sigma_stock_pre, S0_stock, dt)

    L_post     = cholesky_corr(rho_post)
    Z_post_cor = np.random.standard_normal((n_sims, n_post, 2)) @ L_post.T

    paths_etf_post   = simulate_gbm_phase(Z_post_cor[:, :, 0], mu_etf_post,   sigma_etf_post,   paths_etf_pre[:, -1],   dt)
    paths_stock_post = simulate_gbm_phase(Z_post_cor[:, :, 1], mu_stock_post, sigma_stock_post, paths_stock_pre[:, -1], dt)

    paths_etf   = np.hstack([paths_etf_pre,   paths_etf_post[:, 1:]])
    paths_stock = np.hstack([paths_stock_pre, paths_stock_post[:, 1:]])

    return paths_etf, paths_stock, n_pre

