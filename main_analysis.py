import argparse
import gc

from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig
from src.dataclasses.event_study_result_class import EventStudyResult

# KEEP
# Didn't review, but all hardcoded logic should be removed.
# Review Later !
# Should be placed in an appropriate class and should be refactored.

def cleanup(runner : EventStudyRunner, result: EventStudyResult) -> None:
    del runner
    del result
    gc.collect()

def run_analysis(
    stock_ticker: str,
    inclusion_date: str,
    etf_ticker: str = "SPY",
    windows_days: int = 504,
    roll_window: int = 60,
    simulations: int = 1000,
    run_simulation: bool = True,
    make_plots: bool = True,
    store_paths: bool = True,
):
    config = EventStudyConfig(
        stock_ticker=stock_ticker,
        etf_ticker=etf_ticker,
        inclusion_date=inclusion_date,
        windows_days=windows_days,
        roll_window=roll_window,
        simulations=simulations,

        run_simulation=run_simulation,
        make_plots=make_plots,
        store_paths=store_paths,
    )
    # Runs the configuaration this is fine
    runner = EventStudyRunner(config)
    result = runner.run()

    # This is too much for
    print("\nFull simulation completed.")
    print(f"Ticker: {config.stock_ticker}")
    print(f"ETF: {config.etf_ticker}")
    print(f"Event date: {result.t_star.date()}")
    print(f"Window: {config.windows_days} trading days")
    print(f"Pre correlation: {result.rho_pre:.3f}")
    print(f"Post correlation: {result.rho_post:.3f}")
    print(f"Delta rho: {result.empirical_metrics_delta['delta_rho']:.3f}")
    print(f"Pre beta: {result.beta_pre:.3f}")
    print(f"Post beta: {result.beta_post:.3f}")
    print(f"Chow test: F = {result.F_stat:.3f}, p = {result.p_val:.4f}")

    if result.realised_corr_pre is not None:
        print(f"Simulated realised pre correlation: {result.realised_corr_pre:.3f}")
        print(f"Simulated realised post correlation: {result.realised_corr_post:.3f}")

    summary = {
        "ticker": config.stock_ticker,
        "etf": config.etf_ticker,
        "inclusion_date": inclusion_date,
        "event_date": result.t_star.date(),
        "windows_days": config.windows_days,
        "rho_pre": result.rho_pre,
        "rho_post": result.rho_post,
        "delta_rho": result.empirical_metrics_delta["delta_rho"],
        "beta_pre": result.beta_pre,
        "beta_post": result.beta_post,
        "F_stat": result.F_stat,
        "p_val": result.p_val,
        "realised_corr_pre": result.realised_corr_pre,
        "realised_corr_post": result.realised_corr_post,
    }
    # Not a good practice better to be implemented as a helper in another class or as util
    cleanup(runner, result)
    return summary


def main():
    """
    Entrypoint for deep analysis of a single stock.
    :return: None
    """
    parser = argparse.ArgumentParser(
        description="Run ETF event study analysis for one stock."
    )

    parser.add_argument(
        "--ticker",
        required=True,
        help="Stock ticker, for example AZO, KKR, AAPL."
    )

    parser.add_argument(
        "--date",
        required=True,
        help="Inclusion date in YYYY-MM-DD format."
    )

    parser.add_argument(
        "--etf",
        default="SPY",
        help="ETF ticker. Default: SPY."
    )

    parser.add_argument(
        "--window",
        type=int,
        default=504,
        help="Number of trading days before and after the event. Default: 504."
    )

    parser.add_argument(
        "--roll-window",
        type=int,
        default=60,
        help="Rolling correlation window. Default: 60."
    )

    parser.add_argument(
        "--simulations",
        type=int,
        default=1000,
        help="Number of simulations. Default: 1000."
    )

    parser.add_argument(
        "--no-simulation",
        action="store_true",
        help="Disable GBM simulation."
    )

    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plot generation."
    )

    parser.add_argument(
        "--no-store-paths",
        action="store_true",
        help="Disable storing simulated paths."
    )

    args = parser.parse_args()
# calls run analysis
    run_analysis(
        stock_ticker=args.ticker,
        inclusion_date=args.date,
        etf_ticker=args.etf,
        windows_days=args.window,
        roll_window=args.roll_window,
        simulations=args.simulations,
        run_simulation=not args.no_simulation,
        make_plots=not args.no_plots,
        store_paths=not args.no_store_paths,
    )


if __name__ == "__main__":
    main()