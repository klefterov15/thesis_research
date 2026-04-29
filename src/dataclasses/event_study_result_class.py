from dataclasses import dataclass
import pandas as pd
import numpy as np
from typing import Dict

@dataclass
class EventStudyResult:
    """
    Event Study Result contains all parameters that are returned as results.
    """

    raw: pd.DataFrame
    t_star: pd.Timestamp

    pre: pd.DataFrame
    post: pd.DataFrame

    empirical_metrics_pre: Dict[str, float]
    empirical_metrics_post: Dict[str, float]

    simulated_metrics_pre: Dict[str, np.ndarray]
    simulated_metrics_post: Dict[str, np.ndarray]

    rho_pre: float
    rho_post: float
    # rho_delta: float

    beta_pre: float
    beta_post: float

    r2_pre: float
    r2_post: float

    F_stat: float
    p_val: float

    paths_stock: np.ndarray
    paths_etf: np.ndarray

    roll_corr: pd.Series
