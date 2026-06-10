import pandas as pd
from pathlib import Path
from matplotlib import pyplot as plt


def extract_extreme_rho(filename: str):
    """
    Obtain extreme delta_rho values from the results.csv
    and store them in a separate extreme_rho.csv file.
    :param filename: string
    :return: none
    """

    print('Extracting extreme rho ...')
    try:
        output_file = pd.read_csv(filename)
        output_file = output_file.filter(items=['ticker', 'delta_rho', 'window_days'])
        # print(f"Total rows: {len(output_file)}")
        # print(f"Rows with window_days==504: {len(output_file[output_file['window_days'] == 504])}")
        # print(f"Max delta_rho: {output_file['delta_rho'].max()}")
        output_file = output_file[
            ((output_file['delta_rho'] > 0.4) & (output_file['window_days'] == 504)) |
            ((output_file['delta_rho'] < -0.4) & (output_file['window_days'] == 504))
            ]

        output_str = "results/extreme_rho.csv"
        Path(output_str).parent.mkdir(parents=True, exist_ok=True)

        output_file.to_csv(output_str, index=False)
        print(f"\nExtracted results to: {output_str}")
    except FileNotFoundError:
        print(f"File {filename} not found")


# Helper function to properly parse the inclusion date
def parse_mixed_inclusion_date(date_value) -> pd.Timestamp:
    """
    This function parses ambiguously written inclusion dates and fixes them
    :param date_value: Any
    :return: pd.Timestamp
    """

    date_str = str(date_value).strip()

    # In case the inclusion/exclusion date is passed in the format YYYY-MM-DD:
    if len(date_str) >= 10 and date_str[:4].isdigit():
        return pd.to_datetime(date_str, format='%Y-%m-%d', errors='coerce')

    # Otherwise directly convert to pd.datetime :
    return pd.to_datetime(date_str, format='%d-%m-%Y', errors='coerce')


def avg_delta_per_year(filename: str) -> pd.DataFrame:
    """
    Compute the average delta_rho per year
    :param filename: string
    :return: pd.DataFrame
    """

    df = pd.read_csv(filename)
    df = df.filter(items=["ticker", "date", "delta_rho"])
    if df.empty:
        raise ValueError("No data for delta_rho found")

    df_copy = df.dropna(subset=["date", "delta_rho"]).copy()
    # Not certain if a copy is needed in this case, but I played it safe
    df_copy["date"] = df_copy["date"].apply(parse_mixed_inclusion_date)
    df_copy["year"] = df_copy["date"].dt.year

    # Compute average delta_rho per year using .agg()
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
        output_dir: str = "diagrams"
):
    """
    Generate a bar plot of average delta_rho per year with standard deviation error bars.

    :param dataframe_avg_rho: DataFrame containing year, avg_delta_rho, std_delta_rho.
    :param filename: Output filename without extension.
    :param output_dir: Directory where the plot will be saved.
    :return: None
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
        label="Average Δρ ± 1 std"
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="No average change"
    )

    plt.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in df_plot["avg_delta_rho"]],
        padding=3,
        fontsize=8
    )

    plt.title("Average Δρ by Inclusion Year")
    plt.xlabel("Inclusion year")
    plt.ylabel("Average Δρ = ρ_post - ρ_pre")
    plt.xticks(rotation=45)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.show()


def avg_delta_beta_per_year(filename: str) -> pd.DataFrame:
    """
    Compute the average delta_beta per year
    :param filename: string
    :return: pd.DataFrame
    """
    # This function mimics the behaviour of avg_delta_rho_per_year
    df = pd.read_csv(filename)
    df = df.filter(items=["ticker", "date", "delta_beta"])
    if df.empty:
        raise ValueError("No data for delta_beta found")

    df_copy = df.dropna(subset=["date", "delta_beta"]).copy()
    df_copy["date"] = df_copy["date"].apply(parse_mixed_inclusion_date)
    df_copy["year"] = df_copy["date"].dt.year

    df_avg_yearly = (
        df_copy
        .dropna(subset=["year", "delta_beta"])
        .groupby("year", as_index=False)
        .agg(
            avg_delta_beta=("delta_beta", "mean"),
            std_delta_beta=("delta_beta", "std"),
            count=("delta_beta", "count"),  # this may be in handy for some statistics later
        )
        .sort_values("year")
    )

    df_avg_yearly["std_delta_beta"] = df_avg_yearly["std_delta_beta"].fillna(0)

    return df_avg_yearly


def plot_delta_beta_per_year(
        dataframe_avg_beta: pd.DataFrame,
        filename: str = "delta_beta_per_year_plot",
        output_dir: str = "diagrams"
):
    """
    Generate a bar plot of average delta_beta per year with standard deviation error bars.

    :param dataframe_avg_beta: DataFrame containing year, avg_delta_beta, std_delta_beta.
    :param filename: Output filename without extension.
    :param output_dir: Directory where the plot will be saved.
    :return: None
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
        label="Average Δβ ± 1 std"
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="No average change"
    )

    plt.bar_label(
        bars,
        labels=[f"{v:.3f}" for v in df_plot["avg_delta_beta"]],
        padding=3,
        fontsize=8
    )

    plt.title("Average Δβ by Inclusion Year")
    plt.xlabel("Inclusion year")
    plt.ylabel("Average Δβ = beta_post - beta_pre")
    plt.xticks(rotation=45)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.show()