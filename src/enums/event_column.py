from enum import Enum

class EventColumn(str, Enum):
    INCLUSION="inclusion_date"
    EXCLUSION="exclusion_date"