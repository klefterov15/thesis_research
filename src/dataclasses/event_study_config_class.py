# stores global variables/params for computation
from dataclasses import dataclass
from src.enums.event_type import EventType

@dataclass
class EventStudyConfig :
    """
    Event Study Config is dataclass that holds global parameters within a class.

    @params:
        stock_ticker: string,

        etf_ticker: string,

        inclusion_date: string,

        window_days: int,

        roll_window: int,

        simulations: int,

        dt : float ( a fixed parameter that determines a timestep for a day )
    """

    stock_ticker: str
    etf_ticker: str
    inclusion_date: str
    windows_days: int
    roll_window: int
    simulations: int
    dt: float = 1 / 252  # a time step for a day
    run_simulation: bool = False
    make_plots: bool = False
    store_paths: bool = False
    event_type: EventType = EventType.INCLUSION
    # realised_corr_pre: float | None = None
    # realised_corr_post: float | None = None
