import numpy as np
import matplotlib.pyplot as plt

from src.plotting.plot_paths import make_plot_path


def plot_delta_rho_histogram(df_results, output_name: str ):
    output_path = make_plot_path(output_name)

    plt.figure(figsize=(8, 5))

    vals = df_results["delta_rho"].dropna()

    plt.hist(vals, bins=20, alpha=0.7)
    plt.axvline(0, color="black", linestyle="--", linewidth=1.5, label="No change")
    plt.axvline(vals.mean(), linestyle="-", linewidth=2, label="Mean Δρ")

    plt.title("Distribution of Δρ across events")
    plt.xlabel("Δρ = ρ_post - ρ_pre")
    plt.ylabel("Frequency")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_metric_histograms(
    metrics_pre,
    metrics_post,
    real_pre,
    real_post,
    ticker: str,
    event_date: str,
    window_days: int
):
    """
    Plot histograms of simulated metric distributions for pre vs post,
    and overlay the empirical pre/post values.
    """
    metric_names = list(metrics_pre.keys())

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()

    for idx, name in enumerate(metric_names):
        ax = axes[idx]

        pre_vals = np.asarray(metrics_pre[name], dtype=float)
        post_vals = np.asarray(metrics_post[name], dtype=float)

        pre_vals = pre_vals[np.isfinite(pre_vals)]
        post_vals = post_vals[np.isfinite(post_vals)]

        combined = np.concatenate([pre_vals, post_vals])

        if len(combined) == 0:
            ax.set_title(name, fontsize=11)
            ax.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue

        bins = np.histogram_bin_edges(combined, bins=25)

        ax.hist(pre_vals, bins=bins, alpha=0.55, density=False,
                color="#534AB7", label="Simulated pre")
        ax.hist(post_vals, bins=bins, alpha=0.55, density=False,
                color="#1D9E75", label="Simulated post")

        ax.axvline(pre_vals.mean(), color="#534AB7", linestyle="--", linewidth=1.5, label="Mean simulated pre")
        ax.axvline(post_vals.mean(), color="#1D9E75", linestyle="--", linewidth=1.5, label="Mean simulated post")

        if np.isfinite(real_pre[name]):
            ax.axvline(real_pre[name], color="black", linestyle="-", linewidth=2, label="Empirical pre")
        if np.isfinite(real_post[name]):
            ax.axvline(real_post[name], color="red", linestyle="-", linewidth=2, label="Empirical post")

        ax.set_title(name, fontsize=11)
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)

    if len(metric_names) < len(axes):
        for j in range(len(metric_names), len(axes)):
            axes[j].axis("off")

    fig.suptitle(
        "Distribution of simulated metrics before vs after inclusion\n"
        "(with empirical pre/post values overlaid)",
        fontsize=14,
        y=0.995
    )

    plt.tight_layout()
    output_path = make_plot_path(
        plot_name="simulated_metric_histograms",
        ticker=ticker,
        event_date=event_date,
        window_days=window_days
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()