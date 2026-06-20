from enum import Enum

class Timeframe(str, Enum):
    LATE_NINE =  "btw_1996-1999"
    EARLY_TWO = "btw_2000-2009"
    MID_TWO = "btw_2010-2019"
    LATE_TWO = "btw_2020-2024"
    OVERALL = "btw_1996-2024"