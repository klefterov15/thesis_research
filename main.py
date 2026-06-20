from pathlib import Path
from src.runner.batch_runner import run_batch_experiment
from src.dataclasses.event_study_batch_config import EventStudyBatchConfig
from src.enums.timeframes import Timeframe
from src.enums.event_type import EventType
from src.enums.experiment_type import ExperimentType
from src.enums.event_column import EventColumn
from src.utils.run_post_processing import run_post_processing


def main() -> None:
    """
    Entry point for the inclusion event-study experiment.
    """

    # Params:
    etf_name="SPY"
    window_list=[63, 126, 252, 504]
    filename="sp500_exclusions_2010_2020_clean_100.csv"
    timeframe=Timeframe.MID_TWO.value
    event_type=EventType.EXCLUSION.value
    event_column=EventColumn.EXCLUSION.value
    experiment_type=ExperimentType.REAL.value
    with_simulation=False
    with_plots=False
    with_stored_paths=False
    sim_quantity=0
    roll_window=60
    prefix=f"{event_type}_{timeframe}_{experiment_type}"
    csv_path=f"data/{filename}"
    output_path=f"results/window_correlation_results_{prefix}.csv"

    input_path= Path(csv_path)

    # Check input file exists and is a .csv
    if not input_path.exists():
        raise FileNotFoundError(f"The path {input_path} does not exist !")

    elif input_path.suffix != ".csv":
        raise ValueError(f"The file with filepath:{input_path}, is not a csv file. Please use .csv of that file !")

    else:
        print("Input file accepted!")

    # Prepare the data for the batch event configurator
    batch_config = EventStudyBatchConfig(
        csv_path=csv_path,
        output_path=output_path,
        event_type=EventType.EXCLUSION,
        event_date_column=event_column,
        etf_ticker=etf_name,
        window_list=window_list,
        roll_window=roll_window,
        simulations=sim_quantity,
        run_simulation=with_simulation,
        make_plots=with_plots,
        store_paths=with_stored_paths,
    )

    df_results = run_batch_experiment(batch_config)

    # Post-process the raw data.
    run_post_processing(
        df_results=df_results,
        output_filepath=batch_config.output_path,
        window_list=batch_config.window_list,
        plot_prefix=prefix,
        event_label=event_type,
    )


if __name__ == "__main__":
    main()