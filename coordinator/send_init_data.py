#coordiantor/send_init_data.py
from coordinator.datasets import DatasetBootstrapper

def send_init_data(workers, dataset_root, train_files, worker_powers):
    bootstrapper = DatasetBootstrapper(dataset_root)

    splits = bootstrapper.split_train_by_power(
        train_files=train_files,
        worker_powers=worker_powers
    )

    for worker_id, worker in workers.items():
        zip_bytes = bootstrapper.create_worker_zip(
            worker_id,
            splits[worker_id]
        )

        worker.send({
            "cmd": "INIT_DATA",
            "payload": zip_bytes
        })
