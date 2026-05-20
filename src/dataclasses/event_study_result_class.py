from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class EventStudyResult:
    """
    Stores the output of one event-study run.
    """

    raw: pd.DataFrame
    t_star: pd.Timestamp

    pre: pd.DataFrame
    post: pd.DataFrame

    empirical_metrics_pre: Dict[str, float]
    empirical_metrics_post: Dict[str, float]
    empirical_metrics_delta: Dict[str, float]

    simulated_metrics_pre: Dict[str, np.ndarray]
    simulated_metrics_post: Dict[str, np.ndarray]

    rho_pre: float
    rho_post: float

    beta_pre: float
    beta_post: float

    r2_pre: float
    r2_post: float

    F_stat: float
    p_val: float

    paths_stock: Optional[np.ndarray]
    paths_etf: Optional[np.ndarray]

    roll_corr: pd.Series

    realised_corr_pre: Optional[float] = None
    realised_corr_post: Optional[float] = None

    # add a method to_dict_summary:
    # it should generate a dictionary from the event study result params.