#frontend/app.py

import streamlit as st
import torch
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
# Ensure project root is on sys.path so local packages like `common` are importable when running via Streamlit
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.models.torch_resnet_model import TorchResNetModel




# CONFIG

st.set_page_config(
    page_title="Distributed ML – HAM10000",
    page_icon="🧠",
    layout="wide"
)

DATA_ROOT = Path("data/raw")
RESULTS_DIR = Path("results")
MODEL_PATH = RESULTS_DIR / "final_global_model.pt"
LOG_PATH = RESULTS_DIR / "training_log.json"


CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]



# UTILITIES

@st.cache_resource
def load_model():
    model_adapter = TorchResNetModel(num_classes=7)
    model_adapter.model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu")
    )
    model_adapter.model.eval()
    return model_adapter.model


@st.cache_data
def load_metadata():
    return pd.read_csv(DATA_ROOT / "HAM10000_metadata.csv")


@st.cache_data
def get_image_paths():
    return list((DATA_ROOT / "images").glob("*.jpg"))


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    ])



# SIDEBAR

st.sidebar.title("🧠 Distributed ML Framework")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Validation & Test", "Training Metrics", "Single Image Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** HAM10000")
st.sidebar.markdown("**Model:** ResNet18 (Pretrained)")
st.sidebar.markdown("**Training:** Distributed, Synchronous")


# ======================================================
# PAGE: OVERVIEW
# ======================================================
if page == "Overview":
    st.title("Distributed Machine Learning – HAM10000")
    st.markdown(
        """
        ### Project Overview
        This system demonstrates a **centralized distributed training framework**
        where multiple workers collaboratively train a deep learning model
        on the HAM10000 skin lesion dataset.

        **Key Features**
        - Synchronous round-based distributed training
        - Power-aware data partitioning
        - Timeout-based fault tolerance
        - Centralized post-training evaluation
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Classes", 7)
    col2.metric("Architecture", "ResNet18")
    col3.metric("Rounds", 5)

    if MODEL_PATH.exists():
        st.success(" Final trained model obtained.")
    else:
        st.error(" Final model not found. Train the model first.")


# ======================================================
# PAGE: VALIDATION & TEST
# ======================================================
elif page == "Validation & Test":
    st.title("📊 Validation & Test Evaluation")

    if not MODEL_PATH.exists():
        st.error("Final model not found.")
        st.stop()

    model = load_model()
    metadata = load_metadata()
    transform = get_transform()

    images_dir = DATA_ROOT / "images"

    y_true = []
    y_pred = []

    with st.spinner("Running evaluation..."):
        for _, row in metadata.iterrows():
            img_path = images_dir / f"{row['image_id']}.jpg"
            if not img_path.exists():
                continue

            image = Image.open(img_path).convert("RGB")
            x = transform(image).unsqueeze(0)

            with torch.no_grad():
                output = model(x)
                pred = output.argmax(dim=1).item()

            y_true.append(CLASS_NAMES.index(row["dx"]))
            y_pred.append(pred)

    acc = np.mean(np.array(y_true) == np.array(y_pred)) * 100
    st.metric("Overall Accuracy", f"{acc:.2f}%")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)

    # Classification Report
    st.subheader("Classification Report")
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    st.dataframe(pd.DataFrame(report).transpose())


# ======================================================
# PAGE: TRAINING METRICS
# ======================================================
elif page == "Training Metrics":
    st.title("📈 Training Progress")

    if not LOG_PATH.exists():
        st.warning("Training log not found.")
        st.stop()

    with open(LOG_PATH) as f:
        log = json.load(f)

    df = pd.DataFrame(log)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accuracy vs Round")
        st.line_chart(df.set_index("round")["accuracy"])

    with col2:
        st.subheader("Loss vs Round")
        st.line_chart(df.set_index("round")["loss"])

    st.dataframe(df)


# ======================================================
# PAGE: SINGLE IMAGE PREDICTION
# ======================================================
elif page == "Single Image Prediction":
    st.title("🔍 Single Image Prediction")

    if not MODEL_PATH.exists():
        st.error("Final model not found.")
        st.stop()

    model = load_model()
    transform = get_transform()

    uploaded = st.file_uploader(
        "Upload a skin lesion image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

        x = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(x)
            probs = torch.softmax(output, dim=1).squeeze().numpy()

        pred_idx = probs.argmax()
        st.success(f"Prediction: **{CLASS_NAMES[pred_idx]}**")

        prob_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Probability": probs
        }).sort_values("Probability", ascending=False)

        st.bar_chart(prob_df.set_index("Class"))
