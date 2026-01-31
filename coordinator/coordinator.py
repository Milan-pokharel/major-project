#coordinator/coordiantor.py
from coordinator.worker_registry import WorkerRegistry
from coordinator.scheduler import Scheduler
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from tqdm import tqdm
import threading
import time
from enum import Enum
from coordinator.state import CoordinatorState

from coordinator.utils.streaming import chunk_bytes
from coordinator.datasets.torch_ham10000_adapter import TorchHAM10000DatasetAdapter
from coordinator.aggregation.mean_aggregator import MeanAggregator
from common.serialization import serialize, deserialize
from common.models.torch_resnet_model import TorchResNetModel



class Coordinator:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

        # Streaming state
        self.data_streams = {}
        self.data_progress = {}
        self.data_progress_bars = {}

        # Core components
        self.worker_registry = WorkerRegistry()
        self.scheduler = Scheduler(self.worker_registry, self)

        self.dataset_adapter = TorchHAM10000DatasetAdapter(
            data_root="data/raw",
            image_size=224
        )

        self.aggregator = MeanAggregator()

        self.model_adapter = TorchResNetModel(num_classes=7)
        self.model_adapter.init_model()

        # State
        self.state = CoordinatorState.WAITING_FOR_WORKERS
        self.training_started = False
        self.training_prepared = False

        self.data_ready_workers = set()

        # Training buffers
        self.worker_shards = {}
        self.worker_weights = {}
        self.gradient_buffer = {}
        self.metrics_buffer = {}

    # ==========================
    # USER PERMISSION
    # ==========================
    def wait_for_user_start(self):
        print("\n[Coordinator] Waiting for user permission to start training...")
        while True:
            cmd = input("Start training? (yes/no): ").strip().lower()
            if cmd == "yes":
                if self.state != CoordinatorState.TRAINING:
                    print("[Coordinator] Workers not ready yet.")
                    continue
                print("[Coordinator] Training authorized by user.")
                self.training_started = True
                break

    # ==========================
    # DATA BOOTSTRAP
    # ==========================
    def bootstrap_dataset(self):
        if self.training_prepared:
            return

        print("[Coordinator] Preparing dataset bootstrap...")
        self.dataset_adapter.create_splits()

        power_map = self.worker_registry.worker_power
        self.worker_shards = self.dataset_adapter.split(power_map)

        self.state = CoordinatorState.BOOTSTRAPPING_DATA

        for wid, files in self.worker_shards.items():
            if self.worker_registry.worker_has_data.get(wid):
                print(f"[Coordinator] {wid} already has dataset.")
                self.data_ready_workers.add(wid)
                self.worker_registry.states[wid] = "ready"
                continue

            zip_bytes = self.dataset_adapter.create_zip_for_worker(wid, files)

            # ZIP sanity check
            if not zip_bytes.startswith(b"PK"):
                raise RuntimeError("Invalid ZIP generated")

            chunks = list(chunk_bytes(zip_bytes))

            self.data_streams[wid] = chunks
            self.data_progress[wid] = 0

            self.data_progress_bars[wid] = tqdm(
                total=len(zip_bytes),
                unit="B",
                unit_scale=True,
                desc=f"Coordinator → {wid}",
                leave=True
            )

            self.worker_registry.set_command(wid, {
                "cmd": "INIT_DATA_START"
            })

        if len(self.data_ready_workers) == len(self.worker_registry.workers):
            print("[Coordinator] All workers already had data. Training unlocked.")
            self.state = CoordinatorState.TRAINING
        else:
            self.state = CoordinatorState.WAITING_FOR_DATA_READY
            print("[Coordinator] Waiting for DATA_READY from all workers...")

        self.training_prepared = True

    # ==========================
    # SERVER
    # ==========================
    def start(self):
        print(f"[Coordinator] Listening on {self.host}:{self.port}")
        coordinator = self

        def scheduler_loop():
            while True:
                try:
                    if coordinator.state == CoordinatorState.TRAINING and coordinator.training_started:
                        coordinator.scheduler.schedule()
                    elif coordinator.state == CoordinatorState.FINISHED:
                        return


                except Exception as e:
                    print("[Coordinator] Scheduler error:", e)
                time.sleep(1)

        threading.Thread(target=self.wait_for_user_start, daemon=True).start()
        threading.Thread(target=scheduler_loop, daemon=True).start()

        class RequestHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode())

                if self.path == "/register":
                    coordinator.worker_registry.register_worker(data)
                    if coordinator.worker_registry.all_connected() and coordinator.state == CoordinatorState.WAITING_FOR_WORKERS:
                        coordinator.bootstrap_dataset()
                    self.send_response(200)
                    self.end_headers()

                elif self.path == "/data-ready":
                    wid = data["worker_id"]
                    coordinator.data_ready_workers.add(wid)
                    coordinator.worker_registry.worker_has_data[wid] = True
                    coordinator.worker_registry.states[wid] = "ready"

                    if len(coordinator.data_ready_workers) == len(coordinator.worker_registry.workers):
                        print("[Coordinator] All workers ready. Training unlocked.")
                        coordinator.state = CoordinatorState.TRAINING

                    self.send_response(200)
                    self.end_headers()

                elif self.path == "/submit-gradients":
                    wid = data["worker_id"]

                    coordinator.gradient_buffer[wid] = deserialize(data["weights"])

                    coordinator.metrics_buffer[wid] = data.get("metrics", {})

                    coordinator.worker_registry.finished[wid] = True
                    coordinator.worker_registry.states[wid] = "idle"

                    m = coordinator.metrics_buffer[wid]
                    print(
                        f"[Coordinator] Gradients received from {wid} | "
                        f"Loss: {m.get('loss',0):.4f} | "
                        f"Accuracy: {m.get('accuracy',0):.2f}%"
                    )

                    self.send_response(200)
                    self.end_headers()

            def do_GET(self):
                if self.path.startswith("/next-command"):
                    wid = self.path.split("?worker_id=")[-1]
                    cmd = coordinator.worker_registry.get_command(wid)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(cmd).encode())
                    return

                if self.path.startswith("/next-data-chunk"):
                    wid = self.path.split("?worker_id=")[-1]
                    stream = coordinator.data_streams.get(wid)

                    if stream:
                        chunk = stream.pop(0)
                        coordinator.data_progress[wid] += len(chunk)

                        bar = coordinator.data_progress_bars.get(wid)
                        if bar:
                            bar.update(len(chunk))

                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({
                            "chunk": serialize(chunk)
                        }).encode())
                        return

                    # Stream exhausted → finalize
                    bar = coordinator.data_progress_bars.get(wid)
                    if bar:
                        bar.close()

                    coordinator.data_streams.pop(wid, None)
                    coordinator.data_progress.pop(wid, None)
                    coordinator.data_progress_bars.pop(wid, None)

                    self.send_response(204)
                    self.end_headers()
                    return

            def log_message(self, *args):
                return

        HTTPServer((self.host, self.port), RequestHandler).serve_forever()
