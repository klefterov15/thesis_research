import subprocess
import sys
from pathlib import Path

import pandas as pd

# KEEP
def main():
   # hardcoded; should be changed----------------------
    input_path = Path("data/included_companies_new.csv")
    log_path = Path("results/run_log.csv")

    etf_ticker = "SPY"
    windows_days = 504
    roll_window = 60
    simulations = 1000
    # ------------------------------------------------
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"CSV file not found: {input_path}")

    df = pd.read_csv(input_path)

    required_columns = {"ticker", "inclusion_date"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")

    logs = []

    for run_number, row in enumerate(df.itertuples(index=False), start=1):
        ticker = str(row.ticker).strip()
        inclusion_date = str(row.inclusion_date).strip()

        print("\n" + "=" * 80)
        print(f"Running {run_number}/{len(df)}: {ticker} | {inclusion_date}")
        print("=" * 80)

        command = [
            sys.executable,
            "main_analysis.py", # hardcoded should be changed
            "--ticker",
            ticker,
            "--date",
            inclusion_date,
            "--etf",
            etf_ticker,
            "--window",
            str(windows_days),
            "--roll-window",
            str(roll_window),
            "--simulations",
            str(simulations),
        ]

        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
        )

        print(completed.stdout)
        # The logic should be changed - add verbose success result
        # to track succesful result and not redo the entry points
        # when the runner crashes
        if completed.returncode != 0:
            print(f"FAILED: {ticker} | {inclusion_date}")
            print(completed.stderr)

            logs.append({
                "ticker": ticker,
                "inclusion_date": inclusion_date,
                "status": "failed",
                "return_code": completed.returncode,
                "error": completed.stderr,
            })

        else:
            # this part specifically should be rafactored.
            logs.append({
                "ticker": ticker,
                "inclusion_date": inclusion_date,
                "status": "success",
                "return_code": completed.returncode,
                "error": "",
            })

        pd.DataFrame(logs).to_csv(log_path, index=False)

    print("\nAll runs finished.")
    print(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()