from coordinator.worker_registry import WorkerRegistry
from coordinator.scheduler import Scheduler

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import json
import base64
import gzip
import threading
import time

from tqdm import tqdm

from coordinator.state import CoordinatorState
from coordinator.utils.streaming import chunk_bytes
from coordinator.datasets.torch_ham10000_adapter import TorchHAM10000DatasetAdapter
from coordinator.aggregation.mean_aggregator import MeanAggregator

from common.serialization import serialize, deserialize
from common.models.torch_resnet_model import TorchResNetModel


class Coordinator:

    def __init__(self, host, port):

        self.host = host
        self.port = port

        self.buffer_lock = threading.Lock()

        # dataset streaming
        self.data_streams = {}
        self.data_progress = {}
        self.data_progress_bars = {}

        # core components
        self.worker_registry = WorkerRegistry()
        self.scheduler = Scheduler(self.worker_registry, self)

        self.dataset_adapter = TorchHAM10000DatasetAdapter(
            data_root="data/raw",
            image_size=224,
        )

        self.aggregator = MeanAggregator()

        self.model_adapter = TorchResNetModel(num_classes=7)
        self.model_adapter.init_model()

        # state
        self.state = CoordinatorState.WAITING_FOR_WORKERS
        self.training_started = False
        self.training_prepared = False

        self.data_ready_workers = set()

        # training buffers
        self.worker_shards = {}
        self.worker_weights = {}

        self.gradient_buffer = {}
        self.metrics_buffer = {}

    # ------------------------------------------------
    # USER START PERMISSION
    # ------------------------------------------------
    def wait_for_user_start(self):

        print("\n[Coordinator] Waiting for start permission")

        while True:

            cmd = input("Start training? (yes/no): ").strip().lower()

            if cmd == "yes":

                if self.state != CoordinatorState.TRAINING:
                    print("[Coordinator] Workers not ready")
                    continue

                print("[Coordinator] Training authorized")
                self.training_started = True
                break

    # ------------------------------------------------
    # DATA BOOTSTRAP
    # ------------------------------------------------
    def bootstrap_dataset(self):

        if self.training_prepared:
            return

        print("[Coordinator] Preparing dataset bootstrap")

        self.dataset_adapter.create_splits()

        power_map = self.worker_registry.worker_power
        self.worker_shards = self.dataset_adapter.split(power_map)

        self.state = CoordinatorState.BOOTSTRAPPING_DATA

        for wid, files in self.worker_shards.items():

            if self.worker_registry.worker_has_data.get(wid):

                print(f"[Coordinator] {wid} already has dataset")

                self.data_ready_workers.add(wid)
                self.worker_registry.states[wid] = "ready"
                continue

            zip_bytes = self.dataset_adapter.create_zip_for_worker(
                wid,
                files,
            )

            self.data_streams[wid] = chunk_bytes(zip_bytes)

            self.data_progress[wid] = 0

            self.data_progress_bars[wid] = tqdm(
                total=len(zip_bytes),
                unit="B",
                unit_scale=True,
                desc=f"Coordinator → {wid}",
            )

            self.worker_registry.set_command(
                wid,
                {"cmd": "INIT_DATA_START"},
            )

        if len(self.data_ready_workers) == len(self.worker_registry.workers):

            print("[Coordinator] All workers already have data")
            self.state = CoordinatorState.TRAINING

        else:

            self.state = CoordinatorState.WAITING_FOR_DATA_READY
            print("[Coordinator] Waiting for DATA_READY")

        self.training_prepared = True

    # ------------------------------------------------
    # START SERVER
    # ------------------------------------------------
    def start(self):

        coordinator = self

        print(f"[Coordinator] Listening on {self.host}:{self.port}")

        def scheduler_loop():

            while True:

                try:

                    if (
                        coordinator.state == CoordinatorState.TRAINING
                        and coordinator.training_started
                    ):
                        coordinator.scheduler.schedule()

                    elif coordinator.state == CoordinatorState.FINISHED:
                        return

                except Exception as e:
                    print("[Coordinator] Scheduler error:", e)

                time.sleep(0.2)

        threading.Thread(target=self.wait_for_user_start, daemon=True).start()
        threading.Thread(target=scheduler_loop, daemon=True).start()

        class RequestHandler(BaseHTTPRequestHandler):

            # ------------------------
            # POST REQUESTS
            # ------------------------
            def do_POST(self):

                try:

                    length = int(self.headers.get("Content-Length", 0))
                    raw = self.rfile.read(length)

                    data = json.loads(raw.decode())

                except Exception:
                    self.send_response(400)
                    self.end_headers()
                    return

                if self.path == "/register":

                    coordinator.worker_registry.register_worker(data)

                    if (
                        coordinator.worker_registry.all_connected()
                        and coordinator.state
                        == CoordinatorState.WAITING_FOR_WORKERS
                    ):
                        coordinator.bootstrap_dataset()

                    self.send_response(200)
                    self.end_headers()
                    return

                if self.path == "/data-ready":

                    wid = data["worker_id"]

                    coordinator.data_ready_workers.add(wid)
                    coordinator.worker_registry.worker_has_data[wid] = True
                    coordinator.worker_registry.states[wid] = "ready"

                    if len(coordinator.data_ready_workers) == len(
                        coordinator.worker_registry.workers
                    ):
                        print("[Coordinator] All workers ready")
                        coordinator.state = CoordinatorState.TRAINING

                    self.send_response(200)
                    self.end_headers()
                    return

                if self.path == "/submit-gradients":

                    wid = data["worker_id"]
                    round_id = data["round_id"]

                    if (
                        round_id != coordinator.scheduler.round
                        or not coordinator.scheduler.round_active
                    ):
                        self.send_response(400)
                        self.end_headers()
                        return

                    compressed = base64.b64decode(data["weights"])
                    serialized = gzip.decompress(compressed).decode()

                    weights = deserialize(serialized)

                    with coordinator.buffer_lock:

                                coordinator.gradient_buffer[wid] = weights
                                coordinator.metrics_buffer[wid] = data.get("metrics", {})

                    coordinator.worker_registry.finished[wid] = True
                    coordinator.worker_registry.states[wid] = "idle"

                    self.send_response(200)
                    self.end_headers()
                    return

                self.send_response(404)
                self.end_headers()

            # ------------------------
            # GET REQUESTS
            # ------------------------
            def do_GET(self):

                # worker command polling
               if self.path.startswith("/next-command"):

                wid = self.path.split("?worker_id=")[-1]

                cmd = coordinator.worker_registry.get_command(wid)

                if not cmd:
                    cmd = {"cmd": "WAIT"}

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()

                try:
                    self.wfile.write(json.dumps(cmd).encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass

                return

                # dataset streaming
                if self.path.startswith("/next-data-chunk"):

                    wid = self.path.split("?worker_id=")[-1]

                    stream = coordinator.data_streams.get(wid)

                    if stream:

                        chunk = next(stream, None)

                        if chunk is not None:

                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()

                            self.wfile.write(
                                json.dumps(
                                    {
                                        "chunk": base64.b64encode(chunk).decode()
                                    }
                                ).encode()
                            )

                            return

                    self.send_response(204)
                    self.end_headers()

            def log_message(self, *args):
                return

        ThreadingHTTPServer(
            (self.host, self.port),
            RequestHandler,
        ).serve_forever()