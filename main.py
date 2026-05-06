from pathlib import Path

import pandas as pd

from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.utils.computation_utils import plot_delta_rho_histogram


def main():
    window_list = [63, 126, 252, 504]
    timeframe = "btw.2020-2024"
    input_path = Path("data/sp500_additions_2020_2024_clean.csv")
    output_path = Path(f"results/window_correlation_results{timeframe}.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    results = []

    for w in window_list:

        print (f"Current window size: {w}")


        for row in df.itertuples(index=False):

            ticker = row.ticker
            inclusion_date = row.inclusion_date
            print(f"Running {ticker} | {inclusion_date} | {w}d")

            # set up the configuration for running the event
            config = EventStudyConfig(
                stock_ticker=ticker,
                etf_ticker="SPY",
                inclusion_date=inclusion_date,
                windows_days=w,
                roll_window=60,
                simulations=0,
                run_simulation=False,
                make_plots=False,
                store_paths=False
            )

            try:
                runner = EventStudyRunner(config)
                result = runner.run()

                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": w,

                    "rho_pre": result.rho_pre,
                    "rho_post": result.rho_post,
                    "delta_rho": result.empirical_metrics_delta["delta_rho"],

                    "beta_pre": result.beta_pre,
                    "beta_post": result.beta_post,
                    "delta_beta": result.empirical_metrics_delta.get("delta_beta"),

                    "r2_pre": result.r2_pre,
                    "r2_post": result.r2_post,
                    "delta_r2": result.empirical_metrics_delta.get("delta_r2"),

                    "chow_F": result.F_stat,
                    "chow_p": result.p_val,
                    "chow_significant": result.p_val < 0.05,

                    "pre_len": len(result.pre),
                    "post_len": len(result.post),
                })

            except Exception as e:
                print(f"FAILED: {ticker} | {inclusion_date} | {w}d | {e}")

                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": w,
                    "error": str(e),
                })
        # df_results_per_window = pd.DataFrame(results)
        # if "delta_rho" in df_results_per_window:
        #     df_results_per_window = df_results_per_window.sort_


    df_results = pd.DataFrame(results)

    # Structure the results based on ticker and windows days
    if "delta_rho" in df_results.columns:
        df_results = df_results.sort_values(
            by=["ticker", "window_days"],
            na_position="last"
        )

    print(df_results)

    df_results.to_csv(output_path, index=False)
    print(f"\nSaved results to: {output_path}")
    # Remove empty cells from the delta_rho:
    successful_results = df_results.dropna(subset=["delta_rho"])

    if not successful_results.empty:
        plot_delta_rho_histogram(successful_results, f"delta_rho_histogram_all_windows_{timeframe}")

        for w in window_list:

            df_window = successful_results[successful_results["window_days"] == w]

            if not df_window.empty:
                plot_delta_rho_histogram(df_window, f"delta_rho_histogram_{w}_days")
            else:
                print(f"No results found for delta_rho in the {w} days window!")
    else:
        print("No successful delta_rho values found; histogram skipped.")


if __name__ == "__main__":
    main()