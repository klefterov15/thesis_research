import pandas as pd
from pathlib import Path
from src.enums.delta_column import DeltaColumn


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


def parse_mixed_event_date(date_value) -> pd.Timestamp :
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
        res = pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")
        assert isinstance(res, pd.Timestamp)
        return res

    res = pd.to_datetime(date_str, format="%d-%m-%Y", errors="coerce")
    assert isinstance(res, pd.Timestamp)
    return res


def avg_delta_per_year(filename: str, delta_type: DeltaColumn) -> pd.DataFrame:
    """
    Compute the average and standard deviation of a given delta per event year.

    :param filename: (Takes as string) Path to results CSV.
    :param delta_type: (Enumerator) Delta type to use.
    :return: DataFrame with year, avg_delta, std_delta, count.
    """

    delta_col = delta_type.value

    df = pd.read_csv(filename)
    df = df.filter(items=["ticker", "event_date", delta_col])

    if df.empty:
        raise ValueError("No data for delta_rho found.")

    df_copy = df.dropna(subset=["event_date", delta_col]).copy()

    df_copy["event_date"] = df_copy["event_date"].apply(parse_mixed_event_date)
    df_copy = df_copy.dropna(subset=["event_date"])

    df_copy["year"] = df_copy["event_date"].dt.year

    df_avg_yearly = pd.DataFrame()

    suffix_map = {
        DeltaColumn.RHO.value: "delta_rho",
        DeltaColumn.BETA.value: "delta_beta",
        DeltaColumn.rSQUARED.value: "delta_r2",
    }

    if delta_col in suffix_map:

        suffix = suffix_map[delta_col]

        avg_col = f"avg_{suffix}"
        std_col : str = f"std_{suffix}"

        df_avg_yearly = (
            df_copy
            .dropna(subset=["year", delta_col])
            .groupby("year", as_index=False)
            .agg(**{
                avg_col: (delta_col, "mean"),
                std_col: (delta_col, "std"),
                "count": (delta_col, "count"),
            })
            .sort_values("year")
        )

        assert isinstance(df_avg_yearly, pd.DataFrame)

        df_avg_yearly[std_col] = df_avg_yearly[std_col].fillna(0)

    return df_avg_yearly
