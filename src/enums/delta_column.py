from enum import Enum

class DeltaColumn(str,Enum):
    RHO = "delta_rho"
    BETA = "delta_beta"
    rSQUARED = "delta_r2"
