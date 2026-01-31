#common/ml interfaces /dataset_adapter.py
from abc import ABC, abstractmethod
from typing import Dict, Any


class DatasetAdapter(ABC):
    """
    Coordinator-side dataset abstraction.
    """

    @abstractmethod
    def load(self) -> None:
        """
        Load the full dataset.
        """
        pass

    @abstractmethod
    def split(self, power_map: Dict[str, float]) -> Dict[str, Any]:
        """
        Split dataset into shards based on worker power scores.

        Args:
            power_map: {worker_id: power_score}

        Returns:
            {worker_id: dataset_shard}
        """
        pass

    @abstractmethod
    def serialize(self, shard: Any) -> bytes:
        """
        Serialize dataset shard for network transfer.
        """
        pass
