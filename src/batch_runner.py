import gc
from pathlib import Path
import pandas as pd

from src.dataclasses.event_study_config_class import EventStudyConfig
from src.event_study_runner import EventStudyRunner
# from src.utils.refine_utils import extract_extreme_rho

# REMOVE AND MERGE WITH MAIN()
# Duplicates the behaviour of main() from main.py
# In the form that it is now this should be removed
def run_batch_experiment(
    csv_path: str,
    output_path: str = "results/window_correlation_results.csv",
    etf_ticker: str = "SPY",
    window_list: list[int] | None = None,
    roll_window: int = 60,
    simulations: int = 0,
):
    if window_list is None:
        window_list = [63, 126, 252, 504]

    events_df = pd.read_csv(csv_path)
    results = []

    for row in events_df.itertuples(index=False):
        ticker = row.ticker
        # inconsistent name row.incl_date should be fixed
        inclusion_date = row.incl_date

        for window in window_list:
            print(f"Running {ticker} | {inclusion_date} | {window}d")

            config = EventStudyConfig(
                stock_ticker=ticker,
                etf_ticker=etf_ticker,
                inclusion_date=inclusion_date,
                windows_days=window,
                roll_window=roll_window,
                simulations=simulations,
                run_simulation=False,
                make_plots=False,
                store_paths=False,
            )

            try:
                runner = EventStudyRunner(config)
                result = runner.run()

                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": window,

                    "rho_pre": result.rho_pre,
                    "rho_post": result.rho_post,
                    "delta_rho": result.rho_post - result.rho_pre,

                    "beta_pre": result.beta_pre,
                    "beta_post": result.beta_post,
                    "delta_beta": result.beta_post - result.beta_pre,

                    "r2_pre": result.r2_pre,
                    "r2_post": result.r2_post,
                    "delta_r2": result.r2_post - result.r2_pre,

                    "chow_F": result.F_stat,
                    "chow_p": result.p_val,
                    "chow_significant": result.p_val < 0.05,

                    "pre_len": len(result.pre),
                    "post_len": len(result.post),
                })

            except Exception as e:
                print(f"FAILED: {ticker} | {inclusion_date} | {window}d | {e}")

                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": window,
                    "error": str(e),
                })

            gc.collect()

    results_df = pd.DataFrame(results)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(output_file, index=False)

    print(f"\nSaved results to: {output_file}")
    print(results_df)
    # extract_extreme_rho(filename=output_path)
    return results_df