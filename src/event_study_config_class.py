# stores global variables/params for computation
from dataclasses import dataclass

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
    dt = 1 / 252  # a time step for a day
