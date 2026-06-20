from pathlib import Path
from matplotlib import pyplot as plt
import pandas as pd

def plot_delta_rho_per_year(
    dataframe_avg_rho: pd.DataFrame,
    filename: str = "delta_rho_per_year_plot",
    output_dir: str = "diagrams",
    event_label: str = "Event",
):
    """
    Generate a bar plot of average delta_rho per year with standard deviation error bars.

    :param dataframe_avg_rho: (DataFrame) contains year, avg_delta_rho, std_delta_rho.
    :param filename: (String) Output filename without extension.
    :param output_dir: (String) Directory where the plot will be saved.
    :param event_label: (String) Label used in plot title and x-axis.
    :return: None.
    """

    path_out = Path(output_dir) / f"{filename}.png"
    path_out.parent.mkdir(parents=True, exist_ok=True)

    df_plot = dataframe_avg_rho.sort_values("year").copy()

    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        df_plot["year"].astype(str),
        df_plot["avg_delta_rho"],
        yerr=df_plot["std_delta_rho"],
        capsize=5,
        label="Average Δρ ± 1 std",
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="No average change",
    )

    plt.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in df_plot["avg_delta_rho"]],
        padding=3,
        fontsize=8,
    )

    plt.title(f"Average Δρ by {event_label} Year")
    plt.xlabel(f"{event_label} year")
    plt.ylabel("Average Δρ = ρ_post - ρ_pre")
    plt.xticks(rotation=45)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.show()


def plot_delta_beta_per_year(
    dataframe_avg_beta: pd.DataFrame,
    filename: str = "delta_beta_per_year_plot",
    output_dir: str = "diagrams",
    event_label: str = "Event",
):
    """
    Generate a bar plot of average delta_beta per year with standard deviation error bars.

    :param dataframe_avg_beta: DataFrame containing year, avg_delta_beta, std_delta_beta.
    :param filename: Output filename without extension.
    :param output_dir: Directory where the plot will be saved.
    :param event_label: Label used in plot title and x-axis.
    :return: None.
    """
    path_out = Path(output_dir) / f"{filename}.png"
    path_out.parent.mkdir(parents=True, exist_ok=True)

    df_plot = dataframe_avg_beta.sort_values("year").copy()

    plt.figure(figsize=(12, 6))

    bars = plt.bar(
        df_plot["year"].astype(str),
        df_plot["avg_delta_beta"],
        yerr=df_plot["std_delta_beta"],
        capsize=5,
        label="Average Δβ ± 1 std",
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="No average change",
    )

    plt.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in df_plot["avg_delta_beta"]],
        padding=3,
        fontsize=8,
    )

    plt.title(f"Average Δβ by {event_label} Year")
    plt.xlabel(f"{event_label} year")
    plt.ylabel("Average Δβ = beta_post - beta_pre")
    plt.xticks(rotation=45)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.show()