import gc

from pathlib import Path
import pandas as pd

from src.dataclasses.event_study_config_class import EventStudyConfig
from src.event_study_runner import EventStudyRunner

from src.utils.fetch_data import download_data
# from src.utils.refine_utils import extract_extreme_rho

# REMOVE AND MERGE WITH MAIN()
# In the form that it is now this should be removed
def run_batch_experiment(
    csv_path: str,
    output_path: str = "results/window_correlation_results.csv",
    etf_ticker: str = "SPY",
    window_list: list[int] | None = None,
    roll_window: int = 60,
    simulations: int = 0,
):
    """
    Main batch runner function.
    It downloads data, obtains empirical metrics, generates results and saves in a dedicated file.
    :param csv_path: string
    :param output_path: string
    :param etf_ticker: string
    :param window_list: array
    :param roll_window: integer
    :param simulations: integer
    :return: pd.Dataframe
    """
    # load_data
    if window_list is None:
        window_list = [63, 126, 252, 504]

    max_window = max(window_list)

    events_df = load_events(csv_path)
    events_df = validate_events_dataframe(events_df)

    results = []

    for row in events_df.itertuples(index=False):
        ticker = row.ticker
        inclusion_date = row.inclusion_date

        try:
            raw,t_star = download_event_data(
                inclusion_date, max_window, ticker, etf_ticker
            )

        except Exception as e:

            print(f"FAILED DOWNLOAD: {ticker} | {inclusion_date} | {e}")

            for w in window_list:

                results.append(
                    build_failure_row(ticker, inclusion_date,w, "failed_download", e)
                )
            continue

        for window in window_list:
            try:
                result = run_single_window(
                    ticker, inclusion_date,
                    window, etf_ticker,
                    roll_window, simulations,
                    raw, t_star
                )
                results.append(
                    build_success_row(ticker, inclusion_date, window, result)
                )
            except Exception as e:
                print(f"FAILED: {ticker} | {inclusion_date} | {window}d | {e}")

                results.append(
                    build_failure_row(ticker,inclusion_date, window, "run_failed", e)
                )

            gc.collect()

    results_df = pd.DataFrame(results)
    save_results(results_df, output_path)

    return results_df

def load_events(csv_filepath:str,) -> pd.DataFrame:
    """
    load the csv file
    :param csv_filepath: string
    :return: pd.DataFrame
    """
    if csv_filepath is None:
        raise FileNotFoundError("Cannot read None value for the csv file!")
    events_df = pd.read_csv(csv_filepath)

    return events_df


def validate_events_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the column names of the events dataframe.
    This function also plays the role of a checker for null values in some important columns
    :param df: pd.DataFrame
    :return: pd.DataFrame
    """
    if 'ticker' not in df.columns:
        raise LookupError("Ticker column is missing!")

    if 'inclusion_date' not in df.columns:
        if 'incl_date' not in df.columns:
            raise LookupError("Inclusion date column is missing!")
        df = df.rename(columns={"incl_date": "inclusion_date"})

    if  df['ticker'].isnull().any():
        raise LookupError("Ticker is null!")

    if df['inclusion_date'].isnull().any():
        raise LookupError("Inclusion date contains values equal to null!")

    return df



def download_event_data( inclusion_date, max_window : int, ticker:str, etf_ticker:str = 'SPY') :
    """
    Download the data if it isn't downloaded.
    :param inclusion_date: str
    :param max_window: int
    :param ticker: str
    :param etf_ticker: str
    :return: pd.DataFrame, pd.Timestamp
    """
    raw, t_star =  download_data(
        ticker,
        etf_ticker,
        inclusion_date,
        max_window
    )

    return raw, t_star

def run_single_window(ticker, inclusion_date, window, etf_ticker, roll_window, simulations, raw, t_star) :
    """Do a single window empirical computation for a given ticker and inclusion date."""
    print(f"Running {ticker} | {inclusion_date} | {window}d")

    config = EventStudyConfig(
        stock_ticker=ticker,
        etf_ticker=etf_ticker,
        inclusion_date=inclusion_date,
        windows_days=window,
        roll_window=roll_window,
        simulations=simulations,
        run_simulation=False,
        make_plots=False,
        store_paths=False,
    )
    runner = EventStudyRunner(config)
    result = runner.run(raw=raw, t_star=t_star)

    return result

def build_success_row(ticker, inclusion_date, window, result):
    """
    Generate a dictionary to obtain the results from the results dataclass along with a success status
    :param ticker: str
    :param inclusion_date: str
    :param window: int
    :param result: EventStudyResult instance
    :return: dict
    """
    return {
        "ticker": ticker,
        "inclusion_date": inclusion_date,
        "window_days": window,
        "status": "success",
        "error": "",

        "rho_pre": result.rho_pre,
        "rho_post": result.rho_post,
        "delta_rho": result.empirical_metrics_delta.get("delta_rho"),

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
    }

def build_failure_row(ticker, inclusion_date, window, status, error):
    """Generate a failure row, with verbose description of the error."""
    return {
        "ticker": ticker,
        "inclusion_date": inclusion_date,
        "window_days": window,
        "status": status,
        "error": str(error),
    }

def save_results(results, output_filepath):
    """Save the results in a csv file."""
    output_file = Path(output_filepath)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_file, index=False)

    print(f"\nSaved results to: {output_file}")
    print(results)
