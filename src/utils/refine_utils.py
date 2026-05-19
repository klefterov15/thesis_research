import pandas as pd
from pathlib import Path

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


