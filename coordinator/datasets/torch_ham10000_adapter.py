#coordinaotor/datasets/torch_ham10000_adapter.py
import random
import zipfile
import tempfile
import shutil
from pathlib import Path
from torchvision import transforms
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image

from common.ml_interfaces.dataset_adapter import DatasetAdapter


class TorchHAM10000DatasetAdapter(DatasetAdapter):
    """
    Coordinator-side HAM10000 Dataset Adapter

    Responsibilities:
    - Load metadata + images ONCE (coordinator only)
    - Create file-based train / val / test split
    - Power-aware split of TRAIN files
    - Zip images + metadata for workers
    """

    # ==========================
    # INIT
    # ==========================
    def __init__(self,
                 data_root="data/raw",
                 image_size=128,
                 random_state=42):

        self.data_root = Path(data_root)
        self.image_dir = self.data_root / "images"
        self.csv_path = self.data_root / "HAM10000_metadata.csv"

        if not self.csv_path.exists():
            raise FileNotFoundError("HAM10000_metadata.csv not found in data_root")

        self.image_size = image_size
        self.random_state = random_state

        self.X = None
        self.y = None

        self.train_files = []
        self.val_files = []
        self.test_files = []

        self.val_idx = None
        self.test_idx = None

        # HAM10000 label map (7 classes)
        self.label_map = {
            "akiec": 0,
            "bcc": 1,
            "bkl": 2,
            "df": 3,
            "mel": 4,
            "nv": 5,
            "vasc": 6,
        }

        self.transform = transforms.Compose([
    transforms.Resize((224, 224)),   # ResNet input size
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

    # ==========================
    # REQUIRED (ABSTRACT METHOD)
    # ==========================
    def serialize(self):
        """
        Lightweight dataset metadata (no tensors).
        Required by DatasetAdapter interface.
        """
        return {
            "name": "HAM10000",
            "num_samples": int(len(self.X)) if self.X is not None else 0,
            "num_classes": len(self.label_map),
        }

    # ==========================
    # LOAD FULL DATASET (COORDINATOR ONLY)
    # ==========================
    def load(self):
        print("[Dataset] Loading HAM10000 dataset on coordinator...")

        df = pd.read_csv(self.csv_path)

        images = []
        labels = []

        for _, row in df.iterrows():
            image_id = row["image_id"]
            dx = row["dx"]

            if dx not in self.label_map:
                continue

            img_path = self.image_dir / f"{image_id}.jpg"
            if not img_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            img = self.transform(img)

            images.append(img)
            labels.append(self.label_map[dx])

        if not images:
            raise RuntimeError("No images loaded from HAM10000 dataset")

        self.X = torch.stack(images)
        self.y = torch.tensor(labels, dtype=torch.long)

        print(f"[Dataset] Loaded {len(self.X)} samples.")

        return self.X, self.y

    # ==========================
    # FILE-BASED TRAIN / VAL / TEST SPLIT
    # ==========================
    def create_splits(self, train_ratio=0.7, val_ratio=0.15):
        """
        Split by file paths only (no tensors).
        """
        random.seed(self.random_state)

        all_images = list(self.image_dir.glob("*.jpg"))
        random.shuffle(all_images)

        total = len(all_images)
        train_end = int(total * train_ratio)
        val_end = int(total * (train_ratio + val_ratio))

        self.train_files = all_images[:train_end]
        self.val_files = all_images[train_end:val_end]
        self.test_files = all_images[val_end:]

        print(
            f"[Dataset] Files split → "
            f"Train: {len(self.train_files)}, "
            f"Val: {len(self.val_files)}, "
            f"Test: {len(self.test_files)}"
        )

    # ==========================
    # POWER-AWARE TRAIN SPLIT
    # ==========================
    def split(self, worker_power_map):
        """
        Split TRAIN files proportional to worker power.
        """
        total_power = sum(worker_power_map.values())
        allocations = {}

        files = list(self.train_files)
        start = 0

        for wid, power in worker_power_map.items():
            share = int(len(files) * (power / total_power))
            allocations[wid] = files[start:start + share]
            start += share

        return allocations

    # ==========================
    # ZIP CREATION FOR WORKERS
    # ==========================
    def create_zip_for_worker(self, worker_id, files):
        """
        Creates a ZIP containing:
        - HAM10000_metadata.csv (root)
        - images/*.jpg          (worker shard)
        """
        tmp_dir = tempfile.mkdtemp()
        zip_path = Path(tmp_dir) / f"{worker_id}_data.zip"

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            # ✅ include metadata CSV at root
            z.write(self.csv_path, arcname="HAM10000_metadata.csv")

            # ✅ include images under images/
            for img_path in files:
                arcname = Path("images") / img_path.name
                z.write(img_path, arcname)

        data = zip_path.read_bytes()
        shutil.rmtree(tmp_dir)

        # ZIP sanity check
        if data[:2] != b"PK":
            raise RuntimeError("Invalid ZIP generated for worker")

        return data

    # ==========================
    # ACCESSORS (COORDINATOR)
    # ==========================
    def get_validation_data(self):
        if self.val_idx is None:
            raise RuntimeError("Validation indices not initialized")
        return self.X[self.val_idx], self.y[self.val_idx]

    def get_test_data(self):
        if self.test_idx is None:
            raise RuntimeError("Test indices not initialized")
        return self.X[self.test_idx], self.y[self.test_idx]
