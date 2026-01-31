#coordinator/worker_registry.py
class WorkerRegistry:
    def __init__(self):
        # Worker bookkeeping
        self.workers = []                 # list of worker_ids
        self.worker_power = {}            # worker_id -> power score
        self.states = {}                  # worker_id -> state
        self.worker_has_data = {}         # worker_id -> bool
        self.finished = {}                # worker_id -> bool
        self.commands = {}                # worker_id -> command dict

        # Connection tracking
        self.connected = set()            # set of connected worker_ids
        self.expected_workers = 3     # ⚠️ adjust if needed

    # ==========================
    # WORKER REGISTRATION
    # ==========================
    def register_worker(self, data):
        # ✅ extract worker_id FIRST
        wid = data["worker_id"]

        # 🔒 HARD GUARD: prevent duplicate registration
        if wid in self.connected:
            return

        print("[DEBUG] Raw registration payload:", data)

        power = data.get("power", 1.0)
        has_data = data.get("has_data", False)

        # Register worker
        self.connected.add(wid)
        self.workers.append(wid)
        self.worker_power[wid] = power
        self.worker_has_data[wid] = has_data

        self.states[wid] = "idle"
        self.finished[wid] = False

        # Ensure command slot exists
        self.commands[wid] = {"cmd": "WAIT"}

        print(f"[Coordinator] Worker {wid} connected | Power Score: {power}")

        if self.all_connected():
            print("\n[Coordinator] === ALL WORKERS CONNECTED ===")
            print("[Coordinator] Worker Power Summary:")
            for w, p in self.worker_power.items():
                print(f"  - {w}: {p}")

    # ==========================
    # CONNECTION CHECK (CRITICAL)
    # ==========================
    def all_connected(self) -> bool:
        """
        Returns True when all expected workers are connected.
        """
        return len(self.connected) == self.expected_workers

    # ==========================
    # COMMAND HANDLING
    # ==========================
    def set_command(self, worker_id, command):
        """
        Persist command until worker consumes it.
        """
        self.commands[worker_id] = command

    def get_command(self, worker_id):
        """
        Always return a valid command dict.
        Never return None.
        """
        return self.commands.get(worker_id, {"cmd": "WAIT"})

    # ==========================
    # STATE UPDATES
    # ==========================
    def update_state(self, worker_id, state):
        self.states[worker_id] = state

    # ==========================
    # ROUND COMPLETION
    # ==========================
    def all_finished(self) -> bool:
        if not self.workers:
            return False

        for wid in self.workers:
            if self.finished.get(wid) is not True:
                return False

        return True

    def reset_round(self):
        for wid in self.workers:
            self.finished[wid] = False
            self.states[wid] = "idle"
            self.commands[wid] = {"cmd": "WAIT"}
