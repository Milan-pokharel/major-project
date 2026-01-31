#coordiantor/dataset_bootstrap.py
import os
import zipfile
import tempfile
from typing import Dict, List
from pathlib import Path
import shutil

class DatasetBootstrapper:
    def __init__(self, dataset_root: str):
        self.dataset_root = Path(dataset_root)

    def split_train_by_power(
        self,
        train_files: List[Path],
        worker_powers: Dict[str, float]
    ) -> Dict[str, List[Path]]:
        total_power = sum(worker_powers.values())
        allocations = {}

        start = 0
        files = list(train_files)

        for wid, power in worker_powers.items():
            ratio = power / total_power
            count = int(len(files) * ratio)
            allocations[wid] = files[start:start + count]
            start += count

        return allocations

    def create_worker_zip(
        self,
        worker_id: str,
        files: List[Path]
    ) -> bytes:
        tmp_dir = tempfile.mkdtemp()
        zip_path = Path(tmp_dir) / f"{worker_id}_data.zip"

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                arcname = f.relative_to(self.dataset_root)
                z.write(f, arcname)

        data = zip_path.read_bytes()
        shutil.rmtree(tmp_dir)
        return data
