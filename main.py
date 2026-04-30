from pathlib import Path

import pandas as pd

from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.utils.computation_utils import plot_delta_rho_histogram


def main():
    window_list = [63, 126, 252, 504]

    input_path = Path("data/included_companies_new.csv")
    output_path = Path("results/window_correlation_results.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    results = []

    for row in df.itertuples(index=False):
        ticker = row.ticker
        inclusion_date = row.inclusion_date

        for w in window_list:
            print(f"Running {ticker} | {inclusion_date} | {w}d")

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

    df_results = pd.DataFrame(results)

    if "delta_rho" in df_results.columns:
        df_results = df_results.sort_values(
            by=["ticker", "window_days"],
            na_position="last"
        )

    print(df_results)

    df_results.to_csv(output_path, index=False)
    print(f"\nSaved results to: {output_path}")

    successful_results = df_results.dropna(subset=["delta_rho"])

    if not successful_results.empty:
        plot_delta_rho_histogram(successful_results)
    else:
        print("No successful delta_rho values found; histogram skipped.")


if __name__ == "__main__":
    main()