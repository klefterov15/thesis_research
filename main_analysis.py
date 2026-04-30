from src.event_study_runner import EventStudyRunner
from src.dataclasses.event_study_config_class import EventStudyConfig


def main():
    config = EventStudyConfig(
        stock_ticker="AZO",
        etf_ticker="SPY",
        inclusion_date="1997-01-02",
        windows_days=504,
        roll_window=60,
        simulations=1000,

        run_simulation=True,
        make_plots=True,
        store_paths=True
    )

    runner = EventStudyRunner(config)
    result = runner.run()

    print("\nFull simulation completed.")
    print(f"Ticker: {config.stock_ticker}")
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


if __name__ == "__main__":
    main()