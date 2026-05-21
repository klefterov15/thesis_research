from pathlib import Path

def make_plot_path(
    plot_name: str,
    ticker: str | None = None,
    event_date: str | None = None,
    window_days: int | None = None,
    output_dir: str = "diagrams",
    extension: str = "png"
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    parts = [plot_name]

    if ticker is not None:
        parts.append(str(ticker))

    if event_date is not None:
        parts.append(str(event_date).replace("-", ""))

    if window_days is not None:
        parts.append(f"{window_days}d")

    filename = "_".join(parts) + f".{extension}"

    return Path(output_dir) / filename