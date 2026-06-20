import pandas as pd

from src.dataclasses.event_study_config_class import EventStudyConfig
from src.dataclasses.event_study_result_class import EventStudyResult
from src.analysis.stat_test import chow_test
from src.simulation.gbm_simulation import run_simulation
from src.analysis.metrics import (
compute_empirical_metrics,
realised_corr,
compute_simulated_phase_metrics,
compare_empirical_to_simulated,
)
from src.plotting.histogram_plotter import plot_metric_histograms
from src.utils.fetch_data import download_data
from src.utils.split_log_ret import split_log_returns
from src.plotting.event_study_plotter import plot_results

class EventStudyRunner:
    """
    This class orchestrates the main experiments in the thesis.
    """
    def __init__(self, config: EventStudyConfig):
        self.config = config
    # This method performs all tasks at once;
    # Split into smaller methods and combine them in runner
    def run(self, raw=None, t_star=None) -> EventStudyResult:
        """
        The orchestration of the event study
        :param raw: None | pd.DataFrame
        :param t_star: pd.Timestamp
        :return: EventStudyResult
        """

        # 1. Data - method
        raw, t_star = self._get_data(raw=raw, t_star=t_star)

        # 2. Split data into pre- and post- event
        pre,post = self._split_event_windows(raw=raw, t_star=t_star)

        # 3. Empirical metrics - method
        empirical_result = self._compute_empirical_metrics(pre,post)

        # 4. Chow test - method
        f_stat, p_val = self._chow_test(pre, post)

        # 5. Rolling correlation - method
        roll_corr = self._get_rol_corr(pre, post)

        # 6. Optional: create simulation - method
        simulation = self._run_if_enabled(
            pre, post, raw, t_star, empirical_result
        )

        # 7. Optional : get plot for simulation - method
        self._get_plot_if_enabled(
            raw, pre, post, roll_corr, empirical_result, f_stat, p_val, simulation, t_star
        )

        # 8. Free memory in batch mode
        self._remove_paths(simulation)


        # 9. Return EventStudyResult
        return self._build_result(
            raw, t_star, pre, post, f_stat, p_val, empirical_result, simulation, roll_corr
        )


    def _get_data (self, raw, t_star) :
        """
        Download the data if it isn't downloaded.
        :param raw: None | pd.DataFrame
        :param t_star: None | pd.Timestamp
        :return: pd.DataFrame, pd.Timestamp
        """
        if raw is None or t_star is None:
            raw, t_star = download_data(
                self.config.stock_ticker,
                self.config.etf_ticker,
                self.config.inclusion_date,
                self.config.windows_days
            )

        return raw, t_star

    def _split_event_windows (self, raw, t_star)   :

        if raw is  None or t_star is None:
            raise ValueError("Invalid data and inclusion date!")

        pre, post = split_log_returns(
            raw,
            t_star,
            self.config.windows_days
        )
        return pre, post

    def _compute_empirical_metrics(self, pre, post) :
        """
        Compute the empirical metrics based on read stock data
        :param pre: pd.DataFrame
        :param post: pd.DataFrame
        :return: dict
        """
        emp_metrics_pre, emp_metrics_post, emp_metrics_delta = compute_empirical_metrics(
            pre,
            post
        )
        # Should change hardcoded labels because it creates a possibility of failure.
        return {
            "emp_metrics_pre": emp_metrics_pre,
            "emp_metrics_post":emp_metrics_post,
            "emp_metrics_delta":emp_metrics_delta,
            "mu_stock_pre" : emp_metrics_pre["Stock mu (ann.)"],
            "mu_stock_post": emp_metrics_post["Stock mu (ann.)"],
            "sigma_stock_pre": emp_metrics_pre["Stock sigma (ann.)"],
            "sigma_stock_post": emp_metrics_post["Stock sigma (ann.)"],
            "mu_etf_pre": emp_metrics_pre["ETF mu (ann.)"],
            "mu_etf_post": emp_metrics_post["ETF mu (ann.)"],
            "sigma_etf_pre": emp_metrics_pre["ETF sigma (ann.)"],
            "sigma_etf_post": emp_metrics_post["ETF sigma (ann.)"],
            "rho_pre": emp_metrics_pre["Correlation w/ ETF"],
            "rho_post": emp_metrics_post["Correlation w/ ETF"],
            "beta_pre": emp_metrics_pre["Beta w/ ETF"],
            "beta_post": emp_metrics_post["Beta w/ ETF"],
            "r2_pre": emp_metrics_pre["R² w/ ETF"],
            "r2_post": emp_metrics_post["R² w/ ETF"]
        }

    def _chow_test (self, pre, post):
        """Run chow test for current stocks and etf"""

        f_stat, p_val = chow_test(
            pre["ETF"].values,
            pre["Stock"].values,
            post["ETF"].values,
            post["Stock"].values
        )
        return f_stat, p_val

    def _get_rol_corr(self, pre, post):
        """
        Obtain the rolling correlation between pre and post
        :param pre: pd.DataFrame
        :param post: pd.DataFrame
        :return roll_corr: pd.Series
        """
        full_ret = pd.concat([pre, post]).sort_index()

        roll_corr = full_ret["Stock"].rolling(
            self.config.roll_window
        ).corr(full_ret["ETF"])

        return roll_corr

    def _run_if_enabled(self, pre, post, raw, t_star, empirical_result : dict) :
        """
        Create a GBM simulation if self.config.run_simulation is set to true
        :param pre: pd.DataFrame
        :param post: pd.DataFrame
        :param raw: pd.DataFrame
        :param t_star: Timestamp
        :param empirical_result: dict
        :return: dict
        """
        paths_etf = None
        paths_stock = None
        sim_metrics_pre = {}
        sim_metrics_post = {}
        realised_corr_pre = None
        realised_corr_post = None

        if self.config.run_simulation:
            # Run_simulation has extremely large size of arguments ; Convert to a class !
            paths_etf, paths_stock, n_pre = run_simulation(
                pre,
                post,
                raw,
                t_star,
                empirical_result["rho_pre"],
                empirical_result["rho_post"],
                empirical_result["mu_etf_pre"],
                empirical_result["sigma_etf_pre"],
                empirical_result["mu_etf_post"],
                empirical_result["sigma_etf_post"],
                empirical_result["mu_stock_pre"],
                empirical_result["sigma_stock_pre"],
                empirical_result["mu_stock_post"],
                empirical_result["sigma_stock_post"],
                self.config.simulations,
                self.config.dt
            )

            realised_corr_pre, realised_corr_post = realised_corr(
                paths_stock,
                paths_etf,
                n_pre
            )

            sim_metrics_pre, sim_metrics_post = compute_simulated_phase_metrics(
                paths_stock,
                paths_etf,
                n_pre
            )

        return{
            "paths_etf": paths_etf,
            "paths_stock": paths_stock,
            "sim_metrics_pre": sim_metrics_pre,
            "sim_metrics_post": sim_metrics_post,
            "realised_corr_pre": realised_corr_pre,
            "realised_corr_post": realised_corr_post
        }

    def _get_plot_if_enabled(self, raw, pre, post, roll_corr, empirical_result, f_stat, p_value, simulation, t_star):
        """
        Generate plot sif self.config.plot_simulation and self.config.run_simulation are both true.
        :param raw: pd.DataFrame
        :param pre: pd.DataFrame
        :param post: pd.DataFrame
        :param roll_corr: pd.Series
        :param empirical_result: dict
        :param f_stat: float
        :param p_value: float
        :param simulation: dict
        :param t_star: Timestamp
        :return:
        """
        if self.config.run_simulation and self.config.make_plots:
            compare_empirical_to_simulated(
                empirical_result["emp_metrics_pre"],
                empirical_result["emp_metrics_post"],
                simulation["sim_metrics_pre"],
                simulation["sim_metrics_post"]
            )
            # Many arguments used for plotting; create an object that holds this information:
            plot_metric_histograms(
                simulation["sim_metrics_pre"],
                simulation["sim_metrics_post"],
                empirical_result["emp_metrics_pre"],
                empirical_result["emp_metrics_post"],
                self.config.stock_ticker,
                self.config.inclusion_date,
                self.config.windows_days
            )

            plot_results(
                raw, pre, post, roll_corr, simulation["paths_stock"], simulation["paths_etf"],
                t_star, empirical_result["rho_pre"], empirical_result["rho_post"],
                empirical_result["beta_pre"], empirical_result["beta_post"],
                empirical_result["r2_pre"], empirical_result["r2_post"], f_stat, p_value,
                self.config.stock_ticker,
                self.config.etf_ticker,
                self.config.inclusion_date,
                self.config.roll_window,
                self.config.simulations,
                self.config.windows_days
            )

    def _remove_paths(self, simulation):
        """
        if self.config.store_path is false -> remove paths
        :param simulation:
        :return: bool
        """
        if not self.config.store_paths:
            simulation["paths_stock"] = None
            simulation["paths_etf"] = None

        # return self.config.store_paths

    def _build_result(self, raw, t_star, pre, post, f_val, p_val, empirical_results, simulation, roll_corr):
        """
        Create the result
        :param raw: pd.DataFrame
        :param t_star: pd.Timestamp
        :param pre: pd.DataFrame
        :param post: pd.DataFrame
        :param f_val: float
        :param p_val: float
        :param empirical_results: dict
        :param simulation: dict
        :param roll_corr: pd.Series
        :return: EventStudyResult instance
        """
        if raw is None or t_star is None:
            raise ValueError("Raw and t_star cannot be None")

        return EventStudyResult(
            raw = raw,
            t_star = t_star,
            pre = pre,
            post= post,
            empirical_metrics_pre=empirical_results["emp_metrics_pre"],
            empirical_metrics_post=empirical_results["emp_metrics_post"],
            empirical_metrics_delta=empirical_results["emp_metrics_delta"],
            simulated_metrics_pre=simulation["sim_metrics_pre"],
            simulated_metrics_post=simulation["sim_metrics_post"],
            rho_pre=empirical_results["rho_pre"],
            rho_post=empirical_results["rho_post"],
            beta_pre=empirical_results["beta_pre"],
            beta_post=empirical_results["beta_post"],
            r2_pre=empirical_results["r2_pre"],
            r2_post=empirical_results["r2_post"],
            F_stat = f_val,
            p_val = p_val,
            paths_stock=simulation["paths_stock"],
            paths_etf=simulation["paths_etf"],
            roll_corr=roll_corr,
            realised_corr_pre=simulation["realised_corr_pre"],
            realised_corr_post=simulation["realised_corr_post"]
        )
