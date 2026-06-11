from dataclasses import dataclass, field
from src.enums.event_type import EventType

@dataclass
class EventStudyBatchConfig:
    csv_path: str
    output_path: str
    event_type: EventType
    event_date_column: str = "inclusion date"
    etf_ticker: str = "SPY"
    window_list: list[int] = field(default_factory=lambda: [63, 126, 252, 504])
    roll_window: int = 60
    simulations: int = 0
    run_simulation: bool = False
    make_plots: bool = False
    store_paths: bool = False