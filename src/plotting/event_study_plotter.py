import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


from src.plotting.plot_paths import make_plot_path


def plot_results(raw, pre, post, roll_corr, paths_stock, paths_etf,
                 t_star, rho_pre, rho_post, beta_pre, beta_post,
                 r2_pre, r2_post, F_stat, p_val,
                 stock_ticker, etf_ticker, inclusion_date, roll_window, n_sims,
                 window_days):

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[2, :])

    # Panel 1: real prices
    base_stock = raw["Stock"].asof(t_star)
    base_etf   = raw["ETF"].asof(t_star)

    if pd.isna(base_stock) or pd.isna(base_etf):
        raise ValueError("Could not find prices at or before the inclusion date for normalization.")

    norm_stock = raw["Stock"] / base_stock * 100
    norm_etf   = raw["ETF"]   / base_etf   * 100
    assert isinstance(norm_stock, float)
    assert isinstance(norm_etf, float)
    ymin = min(norm_stock.min(), norm_etf.min()) * 0.95 #type: ignore
    ymax = max(norm_stock.max(), norm_etf.max()) * 1.05 #type: ignore

    ax1.plot(norm_stock.index, norm_stock, lw=1.5, color="#534AB7", label=stock_ticker)
    ax1.plot(norm_etf.index,   norm_etf,   lw=1.5, color="#1D9E75", label=etf_ticker, alpha=0.8)
    ax1.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label=f"Event ({inclusion_date})")
    ax1.fill_betweenx([ymin, ymax], pre.index[0],  t_star,         alpha=0.04, color="#534AB7", label="Pre window")
    ax1.fill_betweenx([ymin, ymax], t_star,        post.index[-1], alpha=0.04, color="#1D9E75", label="Post window")
    ax1.set_title(f"Real prices — {stock_ticker} vs {etf_ticker} (indexed to 100 at event)", fontsize=11)
    ax1.legend(fontsize=8, ncol=5)

    # Panel 2: rolling correlation
    ax2.plot(roll_corr.index, roll_corr.values, lw=1.5, color="#534AB7")
    ax2.axvline(t_star, color="#D85A30", lw=1.5, ls="--")
    ax2.axhline(rho_pre,  color="#1D9E75", lw=1, ls=":", alpha=0.7, label=f"Mean pre ρ = {rho_pre:.2f}")
    ax2.axhline(rho_post, color="#D85A30", lw=1, ls=":", alpha=0.7, label=f"Mean post ρ = {rho_post:.2f}")
    ax2.set_ylim(-0.2, 1.0)
    ax2.set_title(f"Rolling {roll_window}-day correlation with {etf_ticker}", fontsize=10)
    ax2.legend(fontsize=8)

    # Panel 3: beta bars
    bars = ax3.bar(
        ["Pre-inclusion", "Post-inclusion"],
        [beta_pre, beta_post],
        color=["#AFA9EC", "#534AB7"], width=0.45, edgecolor="white"
    )
    for bar, r2 in zip(bars, [r2_pre, r2_post]):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"R² = {r2:.2f}", ha="center", va="bottom", fontsize=9
        )
    ax3.set_title(f"OLS beta of {stock_ticker} on {etf_ticker}", fontsize=10)
    ax3.set_ylabel("Beta")
    ax3.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.5)

    # Panel 4: simulated fan chart
    sim_dates = pd.DatetimeIndex(
        [pre.index[0] - pd.tseries.offsets.BDay(1)] + list(pre.index) + list(post.index)
    )
    fan_stock = paths_stock / paths_stock[:, [0]] * 100
    fan_etf   = paths_etf   / paths_etf[:,   [0]] * 100

    for i in range(min(80, n_sims)):
        ax4.plot(sim_dates, fan_stock[i], lw=0.4, color="#534AB7", alpha=0.06)

    ax4.plot(sim_dates, np.median(fan_stock, axis=0), lw=2, color="#534AB7", label=f"{stock_ticker} median sim")
    ax4.plot(sim_dates, np.median(fan_etf,   axis=0), lw=2, color="#1D9E75", label=f"{etf_ticker} median sim")
    ax4.axvline(t_star, color="#D85A30", lw=1.5, ls="--", label="Inclusion event")
    ax4.set_title(f"Simulated paths — {n_sims} Monte Carlo paths (indexed to 100)", fontsize=10)
    ax4.legend(fontsize=9)

    plt.suptitle(
        f"Index inclusion event study: {stock_ticker} vs {etf_ticker}\n"
        f"Chow test: F={F_stat:.2f}, p={p_val:.4f} | "
        f"ρ: {rho_pre:.2f} → {rho_post:.2f} | "
        f"β: {beta_pre:.2f} → {beta_post:.2f}",
        fontsize=12, y=1.01
    )

    output_path = make_plot_path(
        plot_name="inclusion_event_study",
        ticker=stock_ticker,
        event_date=inclusion_date,
        window_days=window_days
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()