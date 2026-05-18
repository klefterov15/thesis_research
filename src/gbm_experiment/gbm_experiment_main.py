from pathlib import Path

import pandas as pd

from src.gbm_experiment.synthetic_gbm_experiment import (
    run_synthetic_correlation_experiment,
    plot_synthetic_delta_rho_histogram,
    plot_synthetic_pre_post_rho_histograms,
    plot_synthetic_delta_beta_histogram,
)


def main():
    n_stocks = 100
    n_days = 504
    event_day = n_days // 2

    mu = 0.08
    sigma = 0.5
    rho_pre = 0.0

    rho_post_values = [0.0, 0.2, 0.4, 0.6, 0.8]

    output_dir = Path("results/synthetic_gbm")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results : list[pd.DataFrame] = []

    for rho_post in rho_post_values:
        print(f"\nRunning synthetic GBM experiment: rho_pre={rho_pre}, rho_post={rho_post}")

        df_results = run_synthetic_correlation_experiment(
            n_stocks=n_stocks,
            n_days=n_days,
            event_day=event_day,
            mu=mu,
            sigma=sigma,
            rho_pre=rho_pre,
            rho_post=rho_post,
            dt=1 / 252,
            seed=42,
        )

        df_results["n_stocks"] = n_stocks
        df_results["n_days"] = n_days
        df_results["event_day"] = event_day
        df_results["mu"] = mu
        df_results["sigma"] = sigma

        all_results.append(df_results)

        rho_label = str(rho_post).replace(".", "_")

        plot_synthetic_delta_rho_histogram(
            df_results=df_results,
            rho_pre=rho_pre,
            rho_post=rho_post,
            output_name=f"synthetic_delta_rho_rho_post_{rho_label}",
        )

        plot_synthetic_pre_post_rho_histograms(
            df_results=df_results,
            rho_pre=rho_pre,
            rho_post=rho_post,
            output_name=f"synthetic_pre_post_rho_rho_post_{rho_label}",
        )

        plot_synthetic_delta_beta_histogram(
            df_results=df_results,
            output_name=f"synthetic_delta_beta_rho_post_{rho_label}",
        )

        print(df_results[[
            "rho_pre_realized",
            "rho_post_realized",
            "delta_rho"
        ]].describe())

    final_results = pd.concat(all_results, ignore_index=True)

    output_path = output_dir / "synthetic_gbm_correlation_experiment.csv"
    final_results.to_csv(output_path, index=False)

    print(f"\nSaved synthetic experiment results to: {output_path}")


if __name__ == "__main__":
    main()