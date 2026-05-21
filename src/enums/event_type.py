from enum import Enum


class EventType(str, Enum):
    INCLUSION = "inclusion"
    EXCLUSION = "exclusion"