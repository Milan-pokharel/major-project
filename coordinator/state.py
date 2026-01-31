
#coordinaotr/state.py
from enum import Enum

class CoordinatorState(Enum):
    WAITING_FOR_WORKERS = 1
    BOOTSTRAPPING_DATA = 2
    WAITING_FOR_DATA_READY = 3
    TRAINING = 4
    FINISHED = 5
