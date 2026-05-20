from pathlib import Path

import pandas as pd

from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.utils.fetch_data import download_data
from src.plotting.histogram_plotter import plot_delta_rho_histogram
from src.utils.refine_utils import avg_delta_per_year, avg_delta_per_year, plot_delta_rho_per_year, \
    plot_delta_rho_per_year, avg_delta_beta_per_year, plot_delta_beta_per_year

# keep this file as entry point but remove implementation logic inside the file
# This should be a simple runner endpoint and main should not create any additional logic
# but just connect and execute.
def main():

    window_list = [63, 126, 252, 504]
    max_window = max(window_list)

    etf_ticker = "SPY"
    timeframe = "btw_1997-2024"
    plot_prefix = "1997-2024_resampled"

    input_path = Path("data/all_included_companies_combined.csv")
    output_path = Path(f"results/window_correlation_results_{timeframe}_1.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    results = []

    for row in df.itertuples(index=False):
        ticker = row.ticker
        inclusion_date = row.inclusion_date

        print(
            f"\nDownloading once for {ticker} | "
            f"{inclusion_date} | max window={max_window}d"
        )

        try:
            raw, t_star = download_data(
                ticker,
                etf_ticker,
                inclusion_date,
                max_window
            )

        except Exception as e:
            print(f"FAILED DOWNLOAD: {ticker} | {inclusion_date} | {e}")

            for w in window_list:
                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": w,
                    "error": f"download failed: {e}",
                })

            continue

        for w in window_list:
            print(f"Running {ticker} | {inclusion_date} | {w}d")

            config = EventStudyConfig(
                stock_ticker=ticker,
                etf_ticker=etf_ticker,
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
                result = runner.run(raw=raw, t_star=t_star)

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
                print(f"FAILED RUN: {ticker} | {inclusion_date} | {w}d | {e}")

                results.append({
                    "ticker": ticker,
                    "inclusion_date": inclusion_date,
                    "window_days": w,
                    "error": str(e),
                })

    df_results = pd.DataFrame(results)

    if "delta_rho" in df_results.columns:
        df_results = df_results.sort_values(
            by=["ticker", "window_days"],
            na_position="last"
        )

    print(df_results)

    df_results.to_csv(output_path, index=False)
    print(f"\nSaved results to: {output_path}")

    if "delta_rho" not in df_results.columns:
        print("No delta_rho column found; histogram skipped.")
        return

    successful_results = df_results.dropna(subset=["delta_rho"])

    if successful_results.empty:
        print("No successful delta_rho values found; histogram skipped.")
        return

    # Overall histogram across all windows
    plot_delta_rho_histogram(
        successful_results,
        output_name=f"{plot_prefix}_delta_rho_histogram_all_windows"
    )

    # One histogram per window
    for w in window_list:
        df_window = successful_results[
            successful_results["window_days"] == w
        ]

        if not df_window.empty:
            plot_delta_rho_histogram(
                df_window,
                output_name=f"{plot_prefix}_delta_rho_histogram_{w}d_"
            )
        else:
            print(f"No successful delta_rho values for {w}d window; histogram skipped.")

    # extract_extreme_rho(filename=str(output_path))

    df_rho = avg_delta_per_year(filename=str(output_path))
    df_beta = avg_delta_beta_per_year(filename=str(output_path))
    plot_delta_rho_per_year(df_rho)
    plot_delta_beta_per_year(df_beta)


if __name__ == "__main__":
    main()