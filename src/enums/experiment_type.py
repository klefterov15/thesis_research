from enum import Enum

class ExperimentType(str, Enum):
    REAL="real"
    CONTROL_GROUP="control_group"