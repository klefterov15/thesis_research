import gc
from pathlib import Path

import pandas as pd

from src.dataclasses.event_study_batch_config import EventStudyBatchConfig
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.enums.event_type import EventType
from src.runner.event_study_runner import EventStudyRunner
from src.utils.fetch_data import download_data


def run_batch_experiment(config: EventStudyBatchConfig) -> pd.DataFrame:
    """
    Run a batch event-study experiment.

    This function:
    1. Loads the event CSV.
    2. Validates and normalizes the event data.
    3. Downloads stock/ETF data once per event.
    4. Runs the event study for each requested window.
    5. Stores both successful and failed results.
    6. Saves the final result DataFrame to CSV.

    :param config: Batch-level event study configuration.
    :return: Result DataFrame.
    """
    max_window = max(config.window_list)

    events_df = load_events(config.csv_path)
    events_df = validate_events_dataframe(
        events_df,
        event_date_column=config.event_date_column,
    )

    results = []

    for row in events_df.itertuples(index=False):
        ticker = row.ticker
        event_date = row.event_date
        assert isinstance(event_date, str)
        assert isinstance(ticker, str)
        try:
            raw, t_star = download_event_data(
                event_date=event_date,
                max_window=max_window,
                ticker=ticker,
                etf_ticker=config.etf_ticker,
            )

        except Exception as error:
            print(f"FAILED DOWNLOAD: {ticker} | {event_date} | {error}")

            for window in config.window_list:
                results.append(
                    build_failure_row(
                        ticker=ticker,
                        event_date=event_date,
                        window=window,
                        status="download_failed",
                        error=error,
                        event_type=config.event_type,
                    )
                )

            continue

        for window in config.window_list:
            try:
                result = run_single_window(
                    ticker=ticker,
                    event_date=event_date,
                    window=window,
                    etf_ticker=config.etf_ticker,
                    roll_window=config.roll_window,
                    simulations=config.simulations,
                    raw=raw,
                    t_star=t_star,
                    event_type=config.event_type,
                    run_simulation=config.run_simulation,
                    make_plots=config.make_plots,
                    store_paths=config.store_paths,
                )

                results.append(
                    result.to_summary_dict(
                        event_type=config.event_type,
                        ticker=ticker,
                        event_date=event_date,
                        window_days=window,
                    )
                )

            except Exception as error:
                print(f"FAILED: {ticker} | {event_date} | {window}d | {error}")

                results.append(
                    build_failure_row(
                        ticker=ticker,
                        event_date=event_date,
                        window=window,
                        status="run_failed",
                        error=error,
                        event_type=config.event_type,
                    )
                )

            gc.collect()

    results_df = pd.DataFrame(results)
    save_results(results_df, config.output_path)

    return results_df


def load_events(csv_filepath: str) -> pd.DataFrame:
    """
    Load the events CSV file.

    :param csv_filepath: Path to the CSV file.
    :return: Loaded DataFrame.
    """
    if csv_filepath is None:
        raise FileNotFoundError("Cannot read None value for the CSV file.")

    csv_path = Path(csv_filepath)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    return pd.read_csv(csv_path)


def validate_events_dataframe(
    df: pd.DataFrame,
    event_date_column: str,
) -> pd.DataFrame:
    """
    Validate and normalize the events DataFrame.

    Required input columns:
        - ticker
        - event_date_column from EventStudyBatchConfig

    Output columns:
        - ticker
        - event_date

    :param df: Input events DataFrame.
    :param event_date_column: Name of the column containing the event date.
    :return: Normalized DataFrame.
    """
    if "ticker" not in df.columns:
        raise LookupError("Ticker column is missing.")

    if event_date_column not in df.columns:
        raise LookupError(f"Event date column is missing: {event_date_column}")

    df = df.rename(columns={event_date_column: "event_date"}).copy()

    if df["ticker"].isnull().any():
        raise LookupError("Ticker column contains null values.")

    if df["event_date"].isnull().any():
        raise LookupError("Event date column contains null values.")

    df["ticker"] = df["ticker"].astype(str).str.strip()
    df["event_date"] = df["event_date"].astype(str).str.strip()

    if (df["ticker"] == "").any():
        raise LookupError("Ticker column contains empty values.")

    if (df["event_date"] == "").any():
        raise LookupError("Event date column contains empty values.")

    return df


def download_event_data(
    event_date: str,
    max_window: int,
    ticker: str,
    etf_ticker: str = "SPY",
):
    """
    Download stock and ETF data around the event date.

    :param event_date: Event date.
    :param max_window: Largest event window.
    :param ticker: Stock ticker.
    :param etf_ticker: ETF ticker.
    :return: Raw price DataFrame and event timestamp.
    """
    raw, t_star = download_data(
        ticker,
        etf_ticker,
        event_date,
        max_window,
    )

    return raw, t_star


def run_single_window(
    ticker: str,
    event_date: str,
    window: int,
    etf_ticker: str,
    roll_window: int,
    simulations: int,
    raw: pd.DataFrame,
    t_star: pd.Timestamp,
    event_type: EventType,
    run_simulation: bool = False,
    make_plots: bool = False,
    store_paths: bool = False,
):
    """
    Run one event-study window for a given ticker and event date.

    :param ticker: Stock ticker.
    :param event_date: Event date.
    :param window: Event window length.
    :param etf_ticker: ETF ticker.
    :param roll_window: Rolling correlation window.
    :param simulations: Number of simulations.
    :param raw: Raw downloaded price data.
    :param t_star: Parsed event timestamp.
    :param event_type: Inclusion or exclusion event type.
    :param run_simulation: Whether to run GBM simulation.
    :param make_plots: Whether to generate event-study plots.
    :param store_paths: Whether to store simulated paths.
    :return: EventStudyResult.
    """
    print(f"Running {ticker} | {event_date} | {window}d")

    config = EventStudyConfig(
        stock_ticker=ticker,
        etf_ticker=etf_ticker,
        inclusion_date=event_date,  # Temporary name; conceptually this is event_date.
        windows_days=window,
        roll_window=roll_window,
        simulations=simulations,
        run_simulation=run_simulation,
        make_plots=make_plots,
        store_paths=store_paths,
        event_type=event_type,
    )

    runner = EventStudyRunner(config)
    result = runner.run(raw=raw, t_star=t_star)

    return result


def build_failure_row(
    ticker: str,
    event_date: str,
    window: int,
    status: str,
    error: Exception,
    event_type: EventType,
) -> dict:
    """
    Generate a failure row with verbose error information.

    :param ticker: Stock ticker.
    :param event_date: Event date.
    :param window: Event window length.
    :param status: Failure status.
    :param error: Raised exception.
    :param event_type: Inclusion or exclusion event type.
    :return: Failure result dictionary.
    """
    return {
        "ticker": ticker,
        "event_type": event_type.value,
        "event_date": event_date,
        "window_days": window,
        "status": status,
        "error": str(error),
    }


def save_results(results: pd.DataFrame, output_filepath: str) -> None:
    """
    Save result DataFrame to CSV.

    :param results: Results DataFrame.
    :param output_filepath: Output CSV path.
    :return: None.
    """
    output_path = Path(output_filepath).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_path, index=False)

    print(f"\nSaved results to: {output_path}")
    print(results) # ignore