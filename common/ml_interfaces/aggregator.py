
#common/ml interfaces /aggregator.py
from abc import ABC, abstractmethod
from typing import Dict, Any


class Aggregator(ABC):
    """
    Coordinator-side aggregation abstraction.
    """

    @abstractmethod
    def aggregate(
        self,
        updates: Dict[str, Any],
        weights: Dict[str, float]
    ) -> Any:
        """
        Aggregate worker updates into a global update.
        """
        pass
