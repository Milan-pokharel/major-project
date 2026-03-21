#coordinaotr/aggregation/mean_aggragator.py
import torch
from common.ml_interfaces.aggregator import Aggregator


class MeanAggregator(Aggregator):
    def aggregate(self, updates, weights):
        if not updates:
            raise RuntimeError("No updates received for aggregation")

        reference_keys = set(next(iter(updates.values())).keys())

        for wid, state_dict in updates.items():
            if set(state_dict.keys()) != reference_keys:
                raise ValueError(f"Inconsistent model keys from worker {wid}")
        total_weight = sum(weights.values())

        # clone first worker's full model
        worker_ids = list(updates.keys())
        aggregated = {
            k: updates[worker_ids[0]][k].clone()
            for k in updates[worker_ids[0]]
        }

        # zero it
        for k in aggregated:
            if aggregated[k].dtype.is_floating_point:
                aggregated[k].zero_()

        # FedAvg
        for wid, state_dict in updates.items():
            w = weights[wid] / total_weight
            for name, tensor in state_dict.items():
                if tensor.dtype.is_floating_point:
                    aggregated[name] += tensor * w

        return aggregated

