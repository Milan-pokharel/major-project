import os
import time
import torch

from common.serialization import serialize
from coordinator.utils.validate import validate_model
from coordinator.state import CoordinatorState


class Scheduler:
    """
    Round-based synchronous distributed training scheduler.
    """

    def __init__(self, worker_registry, coordinator):
        self.worker_registry = worker_registry
        self.coordinator = coordinator

        self.round = 0
        self.max_rounds = 11

        self.round_active = False
        self.round_timeout = 600
        self.round_start_time = None

        self.stop_sent = False

    # ==================================================
    # MAIN LOOP
    # ==================================================
    def schedule(self):

        if self.stop_sent:
            self.coordinator.state = CoordinatorState.FINISHED
            return

        if self.coordinator.state != CoordinatorState.TRAINING:
            return

        if not self.coordinator.training_started:
            return

        if not self.worker_registry.workers:
            return

        # Start new round
        if not self.round_active and self.round < self.max_rounds:
            self._start_new_round()
            return

        # Finish round
        if self.round_active and self._round_should_finish():
            self._finalize_round()

    # ==================================================
    # START NEW ROUND
    # ==================================================
    def _start_new_round(self):

        if self.round_active:
            return

        self.round += 1
        self.round_active = True
        self.round_start_time = time.time()

        print(f"\n[Coordinator] ===== ROUND {self.round} START =====")

        global_weights = self.coordinator.model_adapter.get_weights()

        # Worker weight for FedAvg
        self.coordinator.worker_weights = {
            wid: len(self.coordinator.worker_shards.get(wid, []))
            for wid in self.worker_registry.workers
        }

        for wid in self.worker_registry.workers:

            self.worker_registry.set_command(
                wid,
                {
                    "cmd": "TRAIN",
                    "round_id": self.round,
                    "global_weights": serialize(global_weights),
                    "training_config": {
                        "batch_size": 16,
                        "learning_rate": 3e-4,
                    },
                },
            )

    # ==================================================
    # ROUND FINISH CONDITION
    # ==================================================
    def _round_should_finish(self):

        if self.worker_registry.all_finished():
            return True

        if self.round_start_time:
            elapsed = time.time() - self.round_start_time

            if elapsed > self.round_timeout:
                print(
                    f"[Coordinator] Round {self.round} timeout reached."
                )
                return True

        return False

    # ==================================================
    # FINALIZE ROUND
    # ==================================================
    def _finalize_round(self):

        finished_workers = set(self.coordinator.gradient_buffer.keys())
        all_workers = set(self.worker_registry.workers)

        missing = all_workers - finished_workers

        if missing:
            print(f"[Coordinator] Missing updates ignored: {missing}")

        if not finished_workers:
            print("[Coordinator] No updates received. Skipping round.")
            self._reset_round_state()
            return

        print("[Coordinator] Aggregating model weights (FedAvg)...")

        active_weights = {
            wid: self.coordinator.worker_weights[wid]
            for wid in finished_workers
        }

        aggregated_weights = self.coordinator.aggregator.aggregate(
            self.coordinator.gradient_buffer,
            active_weights,
        )

        self.coordinator.model_adapter.set_weights(aggregated_weights)

        # ----------------------------------------------
        # Compute metrics
        # ----------------------------------------------
        total_loss = 0
        total_acc = 0
        count = 0

        for m in self.coordinator.metrics_buffer.values():
            total_loss += m.get("loss", 0)
            total_acc += m.get("accuracy", 0)
            count += 1

        if count > 0:
            total_loss /= count
            total_acc /= count

        # ----------------------------------------------
        # Validation
        # ----------------------------------------------
        val_acc = validate_model(
            self.coordinator.model_adapter.model,
            self.coordinator.dataset_adapter.val_files,
            "data/raw/HAM10000_metadata.csv",
        )

        print(
            f"[Coordinator] Round {self.round} | "
            f"Train Acc: {total_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

        print(f"[Coordinator] ===== ROUND {self.round} END =====")

        self._reset_round_state()

        if self.round >= self.max_rounds:
            self._finalize_training()

    # ==================================================
    # RESET ROUND STATE
    # ==================================================
    def _reset_round_state(self):

        self.coordinator.gradient_buffer.clear()
        self.coordinator.metrics_buffer.clear()

        self.worker_registry.reset_round()

        self.round_active = False
        self.round_start_time = None

    # ==================================================
    # FINALIZE TRAINING
    # ==================================================
    def _finalize_training(self):

        print("[Coordinator] Training completed.")

        os.makedirs("results", exist_ok=True)

        path = "results/final_global_model.pt"

        model = self.coordinator.model_adapter.model
        model.cpu()
        model.eval()

        torch.save(model.state_dict(), path)

        print(f"[Coordinator] Final model saved → {path}")

        for wid in self.worker_registry.workers:

            self.worker_registry.set_command(
                wid,
                {"cmd": "STOP_TRAINING"},
            )

        self.stop_sent = True
        self.coordinator.state = CoordinatorState.FINISHED

        print("[Coordinator] Coordinator finished training.")