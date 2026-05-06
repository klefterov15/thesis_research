import pandas as pd

from src.dataclasses.event_study_config_class import EventStudyConfig
from src.dataclasses.event_study_result_class import EventStudyResult

import src.utils.computation_utils as utils
from src.utils.fetch_data import download_data
from src.utils.split_log_ret import split_log_returns


class EventStudyRunner:

    def __init__(self, config: EventStudyConfig):
        self.config = config

    def run(self, raw=None, t_star=None) -> EventStudyResult:
        # 1. Data
        if raw is None or t_star is None:
            raw, t_star = download_data(
                self.config.stock_ticker,
                self.config.etf_ticker,
                self.config.inclusion_date,
                self.config.windows_days
            )

        pre, post = split_log_returns(
            raw,
            t_star,
            self.config.windows_days
        )

        # 2. Empirical metrics
        emp_metrics_pre, emp_metrics_post, emp_metrics_delta = utils.compute_empirical_metrics(
            pre,
            post
        )

        mu_stock_pre = emp_metrics_pre["Stock mu (ann.)"]
        mu_stock_post = emp_metrics_post["Stock mu (ann.)"]

        sigma_stock_pre = emp_metrics_pre["Stock sigma (ann.)"]
        sigma_stock_post = emp_metrics_post["Stock sigma (ann.)"]

        mu_etf_pre = emp_metrics_pre["ETF mu (ann.)"]
        mu_etf_post = emp_metrics_post["ETF mu (ann.)"]

        sigma_etf_pre = emp_metrics_pre["ETF sigma (ann.)"]
        sigma_etf_post = emp_metrics_post["ETF sigma (ann.)"]

        rho_pre = emp_metrics_pre["Correlation w/ ETF"]
        rho_post = emp_metrics_post["Correlation w/ ETF"]

        beta_pre = emp_metrics_pre["Beta w/ ETF"]
        beta_post = emp_metrics_post["Beta w/ ETF"]

        r2_pre = emp_metrics_pre["R² w/ ETF"]
        r2_post = emp_metrics_post["R² w/ ETF"]

        # 3. Chow test
        F_stat, p_val = utils.chow_test(
            pre["ETF"].values,
            pre["Stock"].values,
            post["ETF"].values,
            post["Stock"].values
        )

        # 4. Rolling correlation
        full_ret = pd.concat([pre, post]).sort_index()
        roll_corr = full_ret["Stock"].rolling(
            self.config.roll_window
        ).corr(full_ret["ETF"])

        # 5. Optional simulation
        paths_etf = None
        paths_stock = None
        sim_metrics_pre = {}
        sim_metrics_post = {}
        realised_corr_pre = None
        realised_corr_post = None

        if self.config.run_simulation:
            paths_etf, paths_stock, n_pre = utils.run_simulation(
                pre,
                post,
                raw,
                t_star,
                rho_pre,
                rho_post,
                mu_etf_pre,
                sigma_etf_pre,
                mu_etf_post,
                sigma_etf_post,
                mu_stock_pre,
                sigma_stock_pre,
                mu_stock_post,
                sigma_stock_post,
                self.config.simulations,
                self.config.dt
            )

            realised_corr_pre, realised_corr_post = utils.realised_corr(
                paths_stock,
                paths_etf,
                n_pre
            )

            sim_metrics_pre, sim_metrics_post = utils.compute_simulated_phase_metrics(
                paths_stock,
                paths_etf,
                n_pre
            )

            if self.config.make_plots:
                utils.compare_empirical_to_simulated(
                    emp_metrics_pre,
                    emp_metrics_post,
                    sim_metrics_pre,
                    sim_metrics_post
                )

                utils.plot_metric_histograms(
                    sim_metrics_pre,
                    sim_metrics_post,
                    emp_metrics_pre,
                    emp_metrics_post,
                    self.config.stock_ticker,
                    self.config.inclusion_date,
                    self.config.windows_days
                )

                utils.plot_results(
                    raw, pre, post, roll_corr, paths_stock, paths_etf,
                    t_star, rho_pre, rho_post, beta_pre, beta_post,
                    r2_pre, r2_post, F_stat, p_val,
                    self.config.stock_ticker,
                    self.config.etf_ticker,
                    self.config.inclusion_date,
                    self.config.roll_window,
                    self.config.simulations,
                    self.config.windows_days
                )

        # 6. Free memory in batch mode
        if not self.config.store_paths:
            paths_stock = None
            paths_etf = None

        return EventStudyResult(
            raw=raw,
            t_star=t_star,
            pre=pre,
            post=post,

            empirical_metrics_pre=emp_metrics_pre,
            empirical_metrics_post=emp_metrics_post,
            empirical_metrics_delta=emp_metrics_delta,

            simulated_metrics_pre=sim_metrics_pre,
            simulated_metrics_post=sim_metrics_post,

            rho_pre=rho_pre,
            rho_post=rho_post,

            beta_pre=beta_pre,
            beta_post=beta_post,

            r2_pre=r2_pre,
            r2_post=r2_post,

            F_stat=F_stat,
            p_val=p_val,

            paths_stock=paths_stock,
            paths_etf=paths_etf,

            roll_corr=roll_corr,

            realised_corr_pre=realised_corr_pre,
            realised_corr_post=realised_corr_post
        )