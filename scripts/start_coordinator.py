#scripts/start_coordinator.py
from coordinator.coordinator import Coordinator

if __name__ == "__main__":
    HOST = "0.0.0.0"   # listen on all interfaces
    PORT = 8000        # must match worker config

    coordinator = Coordinator(HOST, PORT)
    coordinator.start()
