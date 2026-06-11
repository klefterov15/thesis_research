from dataclasses import dataclass
from typing import Dict, Optional
from src.enums.event_type import EventType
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


    def to_summary_dict(
            self,
            event_type: EventType,
            ticker: str,
            event_date: str,
            window_days: int
    ) -> dict :
        """
            Generate a dictionary to obtain the results from the results dataclass along with a success status
            :param event_type: EventType (enumerator)
            :param event_date: date of the event (datetime string)
            :param ticker: string
            :param window_days: int
            :return: dict
        """
        return {
            "ticker": ticker,
            "event_type": event_type.value,
            "event_date": event_date,
            "window_days": window_days,
            "status": "success",
            "error": "",

            "rho_pre": self.rho_pre,
            "rho_post": self.rho_post,
            "delta_rho": self.empirical_metrics_delta.get("delta_rho"),

            "beta_pre": self.beta_pre,
            "beta_post": self.beta_post,
            "delta_beta": self.empirical_metrics_delta.get("delta_beta"),

            "r2_pre": self.r2_pre,
            "r2_post": self.r2_post,
            "delta_r2": self.empirical_metrics_delta.get("delta_r2"),

            "chow_F": self.F_stat,
            "chow_p": self.p_val,
            "chow_significant": self.p_val < 0.05 if pd.notna(self.p_val) else None,

            "pre_len": len(self.pre),
            "post_len": len(self.post),
        }