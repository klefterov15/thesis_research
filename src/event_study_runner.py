import numpy as np
import pandas as pd
# import warnings
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.dataclasses.event_study_result_class import EventStudyResult
import src.utils.computation_utils as utils
from src.utils.fetch_data import download_data
from src.utils.split_log_ret import split_log_returns

class EventStudyRunner:

    def __init__(self, config: EventStudyConfig):
        self.config = config

    def run(self):

        # number_of_simulations = config.simulations
        # roll_win = config.roll_window

        # 1. Data
        raw, t_star = download_data(self.config.stock_ticker, self.config.etf_ticker, self.config.inclusion_date, self.config.windows_days)
        pre, post = split_log_returns(raw, t_star, self.config.windows_days)

        # 2. Parameter estimation
        mu_etf_pre, sigma_etf_pre = utils.estimate_gbm_params(pre["ETF"])
        mu_etf_post, sigma_etf_post = utils.estimate_gbm_params(post["ETF"])
        mu_stock_pre, sigma_stock_pre = utils.estimate_gbm_params(pre["Stock"])
        mu_stock_post, sigma_stock_post = utils.estimate_gbm_params(post["Stock"])

        rho_pre = utils.estimate_correlation(pre["Stock"], pre["ETF"])
        rho_post = utils.estimate_correlation(post["Stock"], post["ETF"])

        beta_pre, r2_pre = utils.estimate_beta(pre["Stock"], pre["ETF"])
        beta_post, r2_post = utils.estimate_beta(post["Stock"], post["ETF"])

        print(f"\n{'─' * 56}")
        print(f"{'Metric':<26}{'Pre-inclusion':>14}{'Post-inclusion':>16}")
        print(f"{'─' * 56}")
        print(f"{'Stock mu (ann.)':<26}{mu_stock_pre:>14.3f}{mu_stock_post:>16.3f}")
        print(f"{'Stock sigma (ann.)':<26}{sigma_stock_pre:>14.3f}{sigma_stock_post:>16.3f}")
        print(f"{'ETF mu (ann.)':<26}{mu_etf_pre:>14.3f}{mu_etf_post:>16.3f}")
        print(f"{'ETF sigma (ann.)':<26}{sigma_etf_pre:>14.3f}{sigma_etf_post:>16.3f}")
        print(f"{'Correlation w/ ETF':<26}{rho_pre:>14.3f}{rho_post:>16.3f}")
        print(f"{'Beta w/ ETF':<26}{beta_pre:>14.3f}{beta_post:>16.3f}")
        print(f"{'R² w/ ETF':<26}{r2_pre:>14.3f}{r2_post:>16.3f}")
        print(f"{'─' * 56}")

        # 3. Chow test
        F_stat, p_val = utils.chow_test(
            pre["ETF"].values, pre["Stock"].values,
            post["ETF"].values, post["Stock"].values
        )
        print("\nChow structural break test at inclusion date:")
        print(f"  F = {F_stat:.3f}, p = {p_val:.4f} "
              f"{'*** significant' if p_val < 0.05 else '(not significant)'}")

        # 4. Simulation
        paths_etf, paths_stock, n_pre = utils.run_simulation(
            pre, post, raw, t_star,
            rho_pre, rho_post,
            mu_etf_pre, sigma_etf_pre, mu_etf_post, sigma_etf_post,
            mu_stock_pre, sigma_stock_pre, mu_stock_post, sigma_stock_post,
            self.config.simulations, self.config.dt
        )

        rc_pre, rc_post = utils.realised_corr(paths_stock, paths_etf, n_pre)
        print("\nSimulated realized correlations:")
        print(f"  Phase 1 (target {rho_pre:.2f}): {rc_pre:.3f}")
        print(f"  Phase 2 (target {rho_post:.2f}): {rc_post:.3f}")

        # 5. Simulated metric distributions
        sim_metrics_pre, sim_metrics_post = utils.compute_simulated_phase_metrics(
            paths_stock, paths_etf, n_pre
        )

        print("\nSimulated metric means across all paths:")
        print(f"{'─' * 56}")
        print(f"{'Metric':<26}{'Pre-sim mean':>14}{'Post-sim mean':>16}")
        print(f"{'─' * 56}")
        for metric_name in sim_metrics_pre.keys():
            print(
                f"{metric_name:<26}"
                f"{np.nanmean(sim_metrics_pre[metric_name]):>14.3f}"
                f"{np.nanmean(sim_metrics_post[metric_name]):>16.3f}"
            )
        print(f"{'─' * 56}")

        # 6. Empirical metrics and percentile comparison
        emp_metrics_pre, emp_metrics_post, emp_metrics_delta = utils.compute_empirical_metrics(pre, post)
        utils.compare_empirical_to_simulated(
            emp_metrics_pre, emp_metrics_post,
            sim_metrics_pre, sim_metrics_post
        )

        # 7. Rolling correlation
        full_ret = pd.concat([pre, post]).sort_index()
        roll_corr = full_ret["Stock"].rolling(self.config.roll_window).corr(full_ret["ETF"])

        # 8. Histogram plot
        utils.plot_metric_histograms(
            sim_metrics_pre, sim_metrics_post,
            emp_metrics_pre, emp_metrics_post
        )

        # 9. Main event-study plot
        utils.plot_results(
            raw, pre, post, roll_corr, paths_stock, paths_etf,
            t_star, rho_pre, rho_post, beta_pre, beta_post,
            r2_pre, r2_post, F_stat, p_val,
            self.config.stock_ticker, self.config.etf_ticker, self.config.inclusion_date, self.config.roll_window, self.config.simulations
        )

        return EventStudyResult(
            raw=raw,
            t_star=t_star,
            pre=pre,
            post=post,
            empirical_metrics_pre=emp_metrics_pre,
            empirical_metrics_post=emp_metrics_post,
            simulated_metrics_pre=sim_metrics_pre,
            simulated_metrics_post=sim_metrics_post,
            rho_pre=rho_pre,
            rho_post=rho_post,
            # rho_delta=
            beta_pre=beta_pre,
            beta_post=beta_post,
            r2_pre=r2_pre,
            r2_post=r2_post,
            F_stat=F_stat,
            p_val=p_val,
            paths_stock=paths_stock,
            paths_etf=paths_etf,
            roll_corr=roll_corr
        )