import torch
from PIL import Image
from torchvision import transforms
import pandas as pd


def validate_model(model, val_files, csv_path, image_size=224):
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    df = pd.read_csv(csv_path)
    label_lookup = dict(zip(df["image_id"], df["dx"]))

    class_map = {
        "akiec": 0,
        "bcc": 1,
        "bkl": 2,
        "df": 3,
        "mel": 4,
        "nv": 5,
        "vasc": 6,
    }

    correct = 0
    total = 0

    with torch.no_grad():
        for img_path in val_files:
            image = Image.open(img_path).convert("RGB")
            x = transform(image).unsqueeze(0)

            output = model(x)
            pred = output.argmax(dim=1).item()

            image_id = img_path.stem
            true = class_map[label_lookup[image_id]]

            correct += int(pred == true)
            total += 1

    return (correct / total) * 100
