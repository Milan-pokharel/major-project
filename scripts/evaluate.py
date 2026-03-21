#scripts/evaluate.py
import torch
from pathlib import Path
import seaborn as sns
from PIL import Image
import pandas as pd
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

from common.models.torch_resnet_model import TorchResNetModel
from coordinator.datasets.torch_ham10000_adapter import TorchHAM10000DatasetAdapter


# ==================================================
# CONFIG
# ==================================================
DATA_ROOT = Path("data/raw")
MODEL_PATH = Path("results/final_global_model.pt")
IMAGE_SIZE = 224
DEVICE = "cpu"   # keep cpu for evaluation stability


# ==================================================
# HAM10000 LABEL MAP (MUST MATCH TRAINING)
# ==================================================
CLASS_MAP = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}


# ==================================================
# IMAGE TRANSFORM (SAME AS TRAINING)
# ==================================================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ==================================================
# LOAD METADATA CSV (GROUND TRUTH)
# ==================================================
csv_path = DATA_ROOT / "HAM10000_metadata.csv"
df = pd.read_csv(csv_path)


def get_label_from_csv(image_path: Path) -> int:
    image_id = image_path.stem
    row = df[df["image_id"] == image_id]

    if row.empty:
        raise RuntimeError(f"Label not found for image: {image_id}")

    return CLASS_MAP[row.iloc[0]["dx"]]


# ==================================================
# LOAD TRAINED MODEL
# ==================================================
print("[Eval] Loading trained model...")
model_adapter = TorchResNetModel(num_classes=7)
model_adapter.model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)
model = model_adapter.model.to(DEVICE)
model.eval()


# ==================================================
# RECREATE DATASET SPLITS (DETERMINISTIC)
# ==================================================
dataset = TorchHAM10000DatasetAdapter(
    data_root=DATA_ROOT,
    image_size=IMAGE_SIZE
)
dataset.create_splits()

test_files = dataset.test_files
print(f"[Eval] Test samples: {len(test_files)}")


# ==================================================
# EVALUATION LOOP
# ==================================================
correct = 0
total = 0
y_true = []
y_pred = []

with torch.no_grad():
    for img_path in test_files:
        image = Image.open(img_path).convert("RGB")
        x = transform(image).unsqueeze(0).to(DEVICE)

        output = model(x)
        pred = output.argmax(dim=1).item()

        true_label = get_label_from_csv(img_path)

        correct += int(pred == true_label)
        total += 1

        y_true.append(true_label)
        y_pred.append(pred)


accuracy = (correct / total) * 100
print("\n===================================")
print(f"✅ FINAL TEST ACCURACY: {accuracy:.2f}%")
print(f"✅ Correct: {correct} / {total}")
print("===================================")



# 1) classification report
print("Classification report:")
print(classification_report(y_true, y_pred, target_names=list(CLASS_MAP.keys())))

# 2) confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=list(INV_CLASS_MAP.keys()))

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[INV_CLASS_MAP[i] for i in range(len(INV_CLASS_MAP))],
    yticklabels=[INV_CLASS_MAP[i] for i in range(len(INV_CLASS_MAP))],
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("HAM10000 Confusion Matrix")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.show()