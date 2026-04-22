from src.event_study_runner import EventStudyRunner
from src.event_study_config_class import EventStudyConfig

def main():
    config = EventStudyConfig(
        stock_ticker="KKR",
        etf_ticker="SPY",
        inclusion_date="2024-10-18",
        windows_days=252,
        roll_window=60,
        simulations=1000
    )

    runner = EventStudyRunner(config)
    result = runner.run()

    print("\nRun completed successfully.")
    print(f"Event date: {result.t_star.date()}")
    print(f"Pre window length: {len(result.pre)}")
    print(f"Post window length: {len(result.post)}")
    print(f"Pre correlation: {result.rho_pre:.3f}")
    print(f"Post correlation: {result.rho_post:.3f}")
    print(f"Pre beta: {result.beta_pre:.3f}")
    print(f"Post beta: {result.beta_post:.3f}")
    print(f"Chow test: F = {result.F_stat:.3f}, p = {result.p_val:.4f}")


if __name__ == "__main__":
    main()