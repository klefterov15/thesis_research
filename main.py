import pandas as pd
from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.utils.computation_utils import plot_delta_rho_histogram
def main():

    window_list = [63, 126, 252, 504]
    df = pd.read_csv("data/included_companies_new.csv")

    results = []

    for row in df.itertuples(index=False):
        for w in window_list:

            config = EventStudyConfig(
                stock_ticker=row.ticker,
                etf_ticker="SPY",
                inclusion_date=row.inclusion_date,
                windows_days=w,
                roll_window=60,
                simulations=1000
            )

            runner = EventStudyRunner(config)
            result = runner.run()

            results.append({
                "ticker": row.ticker,
                "window": w,
                "rho_pre": result.rho_pre,
                "rho_post": result.rho_post,
                # "delta_rho": result.delta_rho,
                "beta_pre": result.beta_pre,
                "beta_post": result.beta_post,
                "p_value": result.p_val
            })

    df_results = pd.DataFrame(results)
    print(df_results)
    plot_delta_rho_histogram(df_results)
if __name__ == "__main__":
    main()