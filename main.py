from src.batch_runner import run_batch_experiment
from src.dataclasses.event_study_batch_config import EventStudyBatchConfig
from src.enums.event_type import EventType
from src.plotting.histogram_plotter import plot_delta_rho_histogram
from src.utils.refine_utils import (
    avg_delta_per_year,
    avg_delta_beta_per_year,
    plot_delta_rho_per_year,
    plot_delta_beta_per_year,
)


def run_post_processing(
    df_results,
    output_filepath: str,
    window_list: list[int],
    plot_prefix: str,
    event_label: str,
) -> None:
    """
    Run post-processing and generate plots from the batch result DataFrame.
    """
    if "delta_rho" not in df_results.columns:
        raise LookupError("delta_rho column not found in the dataframe.")

    if "status" in df_results.columns:
        successful_results = (
            df_results[df_results["status"] == "success"]
            .dropna(subset=["delta_rho"])
        )
    else:
        successful_results = df_results.dropna(subset=["delta_rho"])

    if successful_results.empty:
        raise ValueError("No successful rows with delta_rho found in the result dataframe.")

    plot_delta_rho_histogram(
        successful_results,
        output_name=f"{plot_prefix}_delta_rho_histogram_all_windows",
    )

    for window in window_list:
        df_window = successful_results[
            successful_results["window_days"] == window
        ]

        if df_window.empty:
            print(f"No successful delta_rho values for {window}d window; histogram skipped.")
            continue

        plot_delta_rho_histogram(
            df_window,
            output_name=f"{plot_prefix}_delta_rho_histogram_{window}d",
        )

    df_rho = avg_delta_per_year(filename=output_filepath)
    df_beta = avg_delta_beta_per_year(filename=output_filepath)

    plot_delta_rho_per_year(
        df_rho,
        filename=f"{plot_prefix}_delta_rho_per_year",
        event_label=event_label,
    )

    plot_delta_beta_per_year(
        df_beta,
        filename=f"{plot_prefix}_delta_beta_per_year",
        event_label=event_label,
    )


def main() -> None:
    """
    Entry point for the inclusion event-study experiment.
    """
    window_list = [63, 126, 252, 504]
    timeframe = "btw_1997-2024"
    plot_prefix = "exclusion_1997-2024_resampled"

    batch_config = EventStudyBatchConfig(
        csv_path="data/sp500_exclusions_all_periods_clean.csv",
        output_path=f"results/window_correlation_results_{timeframe}_2.csv",
        event_type=EventType.INCLUSION,
        event_date_column="inclusion_date",
        etf_ticker="SPY",
        window_list=window_list,
        roll_window=60,
        simulations=0,
        run_simulation=False,
        make_plots=False,
        store_paths=False,
    )

    df_results = run_batch_experiment(batch_config)

    run_post_processing(
        df_results=df_results,
        output_filepath=batch_config.output_path,
        window_list=batch_config.window_list,
        plot_prefix=plot_prefix,
        event_label="Inclusion",
    )


if __name__ == "__main__":
    main()