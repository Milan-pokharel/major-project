#coordinator/main.py

from coordinator.coordinator import Coordinator


def main():
    print("[Coordinator] Starting coordinator node...")

    coordinator = Coordinator(
        host="0.0.0.0",
        port=8000,
    )

    coordinator.start()


if __name__ == "__main__":
    main()


from coordinator.coordinator import Coordinator

def main():
    print("[Coordinator] Starting coordinator node...")
    coordinator = Coordinator(host="0.0.0.0", port=8000)
    coordinator.start()

if __name__ == "__main__":
    main()
