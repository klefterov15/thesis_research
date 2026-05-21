from src.batch_runner import run_batch_experiment
from src.plotting.histogram_plotter import plot_delta_rho_histogram
from src.utils.refine_utils import (
    avg_delta_per_year, plot_delta_rho_per_year, avg_delta_beta_per_year, plot_delta_beta_per_year
)


# keep this file as entry point but remove implementation logic inside the file
# This should be a simple runner endpoint and main should not create any additional logic
# but just connect and execute.
def main():
    # Params======================================================================
    window_list = [63, 126, 252, 504]
    etf_ticker = "SPY"
    timeframe = "btw_1997-2024"
    plot_prefix = "1997-2024_resampled"
    input_filepath = str("data/all_included_companies_combined.csv")
    output_filepath = str(f"results/window_correlation_results_{timeframe}_1.csv")
    # =============================================================================


    df_results = run_batch_experiment(
        input_filepath, output_filepath, etf_ticker, window_list
    )

    if "delta_rho" not in df_results.columns:
        raise LookupError("delta_rho column not found in the dataframe!")

    if "status" in df_results.columns:
        successful_results = df_results[
            df_results["status"] == "successful"
            ].dropna(subset=["delta_rho"])
    else :
        successful_results = df_results.dropna(subset=["delta_rho"])

    if successful_results.empty:
        raise ValueError("No data found in the result dataframe!")

    # Generate histograms
    # 1. Overall histogram across all windows:
    plot_delta_rho_histogram(
        successful_results,
        output_name=f"{plot_prefix}_delta_rho_histogram_all_windows"
    )

    # 2. Histogram for each specific window:
    for w in window_list:
        df_window = successful_results[
            successful_results["window_days"] == w
        ]
        # Unnecessary check I believe
        if not df_window.empty:
            plot_delta_rho_histogram(
                df_window,
                output_name=f"{plot_prefix}_delta_rho_histogram_{w}d_"
            )
        else:
            print(f"No successful delta_rho values for {w}d window; histogram skipped.")

    # extract_extreme_rho(filename=str(output_path))

    df_rho = avg_delta_per_year(filename=str(output_filepath))
    df_beta = avg_delta_beta_per_year(filename=str(output_filepath))
    plot_delta_rho_per_year(df_rho)
    plot_delta_beta_per_year(df_beta)

if __name__ == "__main__":
    main()