from src.utils.refine_utils import (
avg_delta_per_year,
)
from src.plotting.histogram_plotter import plot_delta_rho_histogram
from src.plotting.bar_plots import (
plot_delta_rho_per_year,
plot_delta_beta_per_year,
)
from src.enums.delta_column import DeltaColumn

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

    df_rho = avg_delta_per_year(filename=output_filepath, delta_type=DeltaColumn.RHO)
    df_beta = avg_delta_per_year(filename=output_filepath, delta_type=DeltaColumn.BETA)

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