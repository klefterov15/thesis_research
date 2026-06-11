import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt


def extract_extreme_rho(filename: str):
    """
    Obtain extreme delta_rho values from the results CSV
    and store them in a separate extreme_rho.csv file.

    :param filename: Path to results CSV.
    :return: None.
    """
    print("Extracting extreme rho ...")

    try:
        output_file = pd.read_csv(filename)

        output_file = output_file.filter(
            items=["ticker", "event_type", "event_date", "delta_rho", "window_days"]
        )

        output_file = output_file[
            (
                ((output_file["delta_rho"] > 0.4) | (output_file["delta_rho"] < -0.4))
                & (output_file["window_days"] == 504)
            )
        ]

        output_str = "results/extreme_rho.csv"
        Path(output_str).parent.mkdir(parents=True, exist_ok=True)

        output_file.to_csv(output_str, index=False)
        print(f"\nExtracted results to: {output_str}")

    except FileNotFoundError:
        print(f"File {filename} not found")


def parse_mixed_event_date(date_value) -> pd.Timestamp:
    """
    Parse ambiguously written event dates.

    Supported formats:
        - YYYY-MM-DD
        - DD-MM-YYYY

    :param date_value: Raw date value.
    :return: Parsed pandas Timestamp.
    """
    date_str = str(date_value).strip()

    if len(date_str) >= 10 and date_str[:4].isdigit():
        return pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")

    return pd.to_datetime(date_str, format="%d-%m-%Y", errors="coerce")


def avg_delta_per_year(filename: str) -> pd.DataFrame:
    """
    Compute the average and standard deviation of delta_rho per event year.

    :param filename: Path to results CSV.
    :return: DataFrame with year, avg_delta_rho, std_delta_rho, count.
    """
    df = pd.read_csv(filename)
    df = df.filter(items=["ticker", "event_date", "delta_rho"])

    if df.empty:
        raise ValueError("No data for delta_rho found.")

    df_copy = df.dropna(subset=["event_date", "delta_rho"]).copy()

    df_copy["event_date"] = df_copy["event_date"].apply(parse_mixed_event_date)
    df_copy = df_copy.dropna(subset=["event_date"])

    df_copy["year"] = df_copy["event_date"].dt.year

    df_avg_yearly = (
        df_copy
        .dropna(subset=["year", "delta_rho"])
        .groupby("year", as_index=False)
        .agg(
            avg_delta_rho=("delta_rho", "mean"),
            std_delta_rho=("delta_rho", "std"),
            count=("delta_rho", "count"),
        )
        .sort_values("year")
    )

    df_avg_yearly["std_delta_rho"] = df_avg_yearly["std_delta_rho"].fillna(0)

    return df_avg_yearly


def plot_delta_rho_per_year(
    dataframe_avg_rho: pd.DataFrame,
    filename: str = "delta_rho_per_year_plot",
    output_dir: str = "diagrams",
    event_label: str = "Event",
):
    """
    Generate a bar plot of average delta_rho per year with standard deviation error bars.

    :param dataframe_avg_rho: DataFrame containing year, avg_delta_rho, std_delta_rho.
    :param filename: Output filename without extension.
    :param output_dir: Directory where the plot will be saved.
    :param event_label: Label used in plot title and x-axis.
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


def avg_delta_beta_per_year(filename: str) -> pd.DataFrame:
    """
    Compute the average and standard deviation of delta_beta per event year.

    :param filename: Path to results CSV.
    :return: DataFrame with year, avg_delta_beta, std_delta_beta, count.
    """
    df = pd.read_csv(filename)
    df = df.filter(items=["ticker", "event_date", "delta_beta"])

    if df.empty:
        raise ValueError("No data for delta_beta found.")

    df_copy = df.dropna(subset=["event_date", "delta_beta"]).copy()

    df_copy["event_date"] = df_copy["event_date"].apply(parse_mixed_event_date)
    df_copy = df_copy.dropna(subset=["event_date"])

    df_copy["year"] = df_copy["event_date"].dt.year

    df_avg_yearly = (
        df_copy
        .dropna(subset=["year", "delta_beta"])
        .groupby("year", as_index=False)
        .agg(
            avg_delta_beta=("delta_beta", "mean"),
            std_delta_beta=("delta_beta", "std"),
            count=("delta_beta", "count"),
        )
        .sort_values("year")
    )

    df_avg_yearly["std_delta_beta"] = df_avg_yearly["std_delta_beta"].fillna(0)

    return df_avg_yearly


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