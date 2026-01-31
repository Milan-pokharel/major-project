#coordinator/scheduler.py
import os
import time
import torch

from common.serialization import serialize
from coordinator.utils.validate import validate_model
from coordinator.state import CoordinatorState


class Scheduler:
    def __init__(self, worker_registry, coordinator):
        self.worker_registry = worker_registry
        self.coordinator = coordinator

        self.round = 0
        self.max_rounds = 7
        self.round_active = False

        # ⏱️ Timeout-based fault tolerance
        self.round_timeout = 300  # seconds
        self.round_start_time = None

        self.stop_sent = False

    # ==================================================
    # MAIN SCHEDULER LOOP (SYNC, ROUND-BASED)
    # ==================================================
    def schedule(self):
        # 🔒 Absolute stop
        if self.coordinator.state == CoordinatorState.FINISHED:
            return

        if self.stop_sent:
            return

        # ⛔ hard gates
        if self.coordinator.state != CoordinatorState.TRAINING:
            return

        if not self.coordinator.training_started:
            return

        if not self.worker_registry.workers:
            return

        # ==================================================
        # ▶️ START NEW ROUND
        # ==================================================
        if not self.round_active and self.round < self.max_rounds:
            self.round += 1
            self.round_active = True
            self.round_start_time = time.time()

            print(f"\n[Coordinator] ===== ROUND {self.round} START =====")

            global_weights = self.coordinator.model_adapter.get_weights()

            # Equal weighting (power-aware can be added later)
            self.coordinator.worker_weights = {
                wid: 1.0 for wid in self.worker_registry.workers
            }

            for wid in self.worker_registry.workers:
                self.worker_registry.set_command(wid, {
                    "cmd": "TRAIN",
                    "round_id": self.round,
                    "global_weights": serialize(global_weights),
                    "training_config": {
                        "batch_size": 16
                    }
                })

            return  # ⏳ wait for workers

        # ==================================================
        # ▶️ FINISH ROUND (ALL FINISHED OR TIMEOUT)
        # ==================================================
        if self.round_active and (
            self.worker_registry.all_finished()
            or (time.time() - self.round_start_time) > self.round_timeout
        ):
            finished_workers = set(self.worker_registry.finished.keys())
            all_workers = set(self.worker_registry.workers)

            if finished_workers != all_workers:
                missing = all_workers - finished_workers
                print(
                    f"[Coordinator] Round {self.round} timeout. "
                    f"Missing workers ignored: {missing}"
                )

            print("[Coordinator] Aggregating gradients...")

            # ==================================================
            # 🔑 AGGREGATE GRADIENTS
            # ==================================================
            print("[Coordinator] Aggregating model weights (FedAvg)...")

            aggregated_weights = self.coordinator.aggregator.aggregate(
                self.coordinator.gradient_buffer,   # name kept, semantics changed
                self.coordinator.worker_weights
            )

            self.coordinator.model_adapter.set_weights(aggregated_weights)



            total_loss = 0.0
            total_acc = 0.0
            count = 0

            for metrics in self.coordinator.metrics_buffer.values():
                total_loss += metrics.get("loss", 0.0)
                total_acc += metrics.get("accuracy", 0.0)
                count += 1

            if count > 0:
                total_loss /= count
                total_acc /= count


            val_acc = validate_model(
                self.coordinator.model_adapter.model,
                self.coordinator.dataset_adapter.val_files,
                "data/raw/HAM10000_metadata.csv"
            )

            # SIDE-BY-SIDE METRICS PRINT
            print(
                f"[Coordinator] Round {self.round} | "
                f"Train Acc: {total_acc:.2f}% | "
                f"Val Acc: {val_acc:.2f}%"
            )

            # ==================================================
            # 🧹 CLEANUP ROUND STATE
            # ==================================================
            self.coordinator.gradient_buffer.clear()
            self.coordinator.metrics_buffer.clear()
            self.worker_registry.reset_round()
            self.round_active = False
            self.round_start_time = None

            print(f"[Coordinator] ===== ROUND {self.round} END =====")

            # ==================================================
            # 🏁 FINALIZE TRAINING
            # ==================================================
            if self.round >= self.max_rounds:
                print("[Coordinator] Training completed. Saving final model.")

                os.makedirs("results", exist_ok=True)
                path = "results/final_global_model.pt"

                self.coordinator.model_adapter.model.cpu()
                self.coordinator.model_adapter.model.eval()

                torch.save(
                    self.coordinator.model_adapter.model.state_dict(),
                    path
                )

                print(f"[Coordinator] Final model saved at: {path}")

                # 🚦 Tell all workers to stop
                for wid in self.worker_registry.workers:
                    self.worker_registry.set_command(wid, {
                        "cmd": "STOP_TRAINING"
                    })

                self.stop_sent = True
                self.coordinator.state = CoordinatorState.FINISHED
                print("[Coordinator] Coordinator entered FINISHED state.")
