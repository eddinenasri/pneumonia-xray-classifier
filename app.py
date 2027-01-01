"""Streamlit demo: pick an example or upload a chest X-ray, get the prediction,
the probabilities and a Grad-CAM heatmap.

Run locally:  streamlit run app.py   (it opens the app in your browser)
"""
import os
import sys
import threading
from io import BytesIO

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image

# Folder containing this file (the project root). All paths are built from it,
# so the app works no matter which folder it is launched from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))      # lets Python find our modules in src/

from dataset import CLASSES, IMG_EXTENSIONS, eval_transform   # src/dataset.py
from gradcam import GradCAM                                   # src/gradcam.py
from train import build_model                                 # src/train.py

MODEL_PATH = os.path.join(BASE_DIR, "results", "outputs", "best_model.pth")
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")
GITHUB_URL = "https://github.com/eddinenasri/pneumonia-xray-classifier"


# ---------------- Model and prediction (unchanged logic) ----------------

# Streamlit re-runs this whole script on every click. @st.cache_resource makes
# this function run only ONCE: the model is loaded a single time and reused.
@st.cache_resource
def load_model():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))   # GPU-trained -> CPU
    model.eval()
    return GradCAM(model, model.layer4), threading.Lock()


def predict(image, gradcam, lock):
    """Returns P(pneumonia) and the X-ray with its Grad-CAM overlay."""
    image = image.convert("RGB")
    x = eval_transform(image).unsqueeze(0)       # SAME preprocessing as validation/test
    # The GradCAM object stores the last activations/gradients, and every visitor
    # shares it: the lock makes simultaneous visitors take turns.
    with lock:
        cam, prob, _ = gradcam(x)                # heatmap, P(pneumonia), predicted class

    # Overlay for display: 60% grayscale X-ray + 40% colored heatmap.
    xray = np.array(image.convert("L").resize((224, 224))) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]          # 0..1 values -> RGB colors
    overlay = 0.6 * np.stack([xray] * 3, axis=-1) + 0.4 * heat
    return prob, (overlay * 255).astype(np.uint8)


def looks_like_color_photo(image):
    """X-rays are grayscale: their pixels have (almost) no color saturation.
    A clearly colorful image is probably not an X-ray. Simple check, not foolproof."""
    saturation = np.array(image.convert("RGB").convert("HSV"))[..., 1]
    return saturation.mean() > 25            # 0 = pure gray, 255 = fully saturated


def pretty_name(filename):
    """'3_normal_false_positive.jpeg' -> 'Normal false positive'."""
    stem = os.path.splitext(filename)[0]
    words = stem.split("_")
    if words[0].isdigit():                   # drop the ordering number
        words = words[1:]
    return " ".join(words).capitalize()


# ---------------- Page setup ----------------
st.set_page_config(page_title="Pneumonia detection from chest X-rays", layout="wide")
gradcam, lock = load_model()

examples = (sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith(IMG_EXTENSIONS))
            if os.path.isdir(EXAMPLES_DIR) else [])

# st.session_state keeps values between reruns. "selected" remembers which image
# to analyze. On the first visit, preload the first example so the page is not empty.
if "selected" not in st.session_state:
    st.session_state.selected = ("example", examples[0]) if examples else None


def select_upload():
    """Called when a file is uploaded: analyze it instead of the current example."""
    if st.session_state.uploader is not None:
        st.session_state.selected = ("upload", st.session_state.uploader.getvalue())


# ---------------- Sidebar: about the model ----------------
with st.sidebar:
    st.header("About the model")
    st.markdown(
        "- **Model:** ResNet18 pretrained on ImageNet, fine-tuned with PyTorch\n"
        "- **Data:** ~5,800 pediatric chest X-rays (Kaggle), split by patient "
        "to avoid leakage\n"
        "- **Output:** NORMAL or PNEUMONIA, with a Grad-CAM heatmap"
    )
    st.subheader("Test set results")
    st.markdown(
        "| Metric | Value |\n|---|---|\n"
        "| Recall (sick patients caught) | 0.992 |\n"
        "| Specificity (healthy cleared) | 0.692 |\n"
        "| ROC-AUC | 0.979 |\n"
        "| Accuracy (baseline 0.625) | 0.880 |"
    )
    st.subheader("Limitations")
    st.markdown(
        "- Many false alarms on healthy X-rays (distribution shift between "
        "training and test data)\n"
        "- Overconfident: probabilities are usually near 0% or 100%, even when wrong\n"
        "- Answers NORMAL or PNEUMONIA for **any** image, even one that is not an X-ray\n"
        "- **Deep Learning project, not a medical device**"
    )
    st.markdown(f"[Code, method and full results on GitHub]({GITHUB_URL})")

# ---------------- Header ----------------
st.title("Pneumonia detection from chest X-rays")
st.markdown("A deep learning model that reads a chest X-ray, predicts **NORMAL** or "
            "**PNEUMONIA**, and shows **where** in the image it found its evidence.")

step1, step2, step3 = st.columns(3)
step1.info("**1. Choose an X-ray**\n\nPick an example on the left or upload your own.")
step2.info("**2. Get the prediction**\n\nThe model outputs a probability of pneumonia.")
step3.info("**3. See the evidence**\n\nThe heatmap shows which regions drove the decision.")

# ---------------- Layout: choose on the left, result on the right ----------------
choose_col, result_col = st.columns([1, 1.7], gap="large")

with choose_col:
    tab_examples, tab_upload = st.tabs(["Try an example", "Upload your own X-ray"])

    with tab_examples:
        if not examples:
            st.write("No example images available.")
        # Grid of 3 thumbnails per row, each with its own button.
        for row_start in range(0, len(examples), 3):
            cols = st.columns(3)
            for col, name in zip(cols, examples[row_start:row_start + 3]):
                col.image(Image.open(os.path.join(EXAMPLES_DIR, name)).convert("L"),
                          caption=pretty_name(name), width="stretch")
                if col.button("Analyze", key=f"btn_{name}", width="stretch"):
                    st.session_state.selected = ("example", name)

    with tab_upload:
        st.file_uploader("Frontal chest X-ray, JPEG or PNG. Other images give "
                         "meaningless results.", type=["jpeg", "jpg", "png"],
                         key="uploader", on_change=select_upload)

with result_col:
    selected = st.session_state.selected
    if selected is None:
        st.info("Choose an example or upload an X-ray to see the result.")
    else:
        source, value = selected
        if source == "example":
            image = Image.open(os.path.join(EXAMPLES_DIR, value))
            title = f"Example: {pretty_name(value)}"
        else:
            image = Image.open(BytesIO(value))
            title = "Your uploaded X-ray"

        if looks_like_color_photo(image):
            st.warning("This image looks like a color photo, not an X-ray. The model only "
                       "knows chest X-rays and will still answer NORMAL or PNEUMONIA, so the "
                       "result below is meaningless.")

        prob, overlay = predict(image, gradcam, lock)
        label = CLASSES[int(prob >= 0.5)]
        color = "red" if label == "PNEUMONIA" else "green"

        st.markdown(f"#### Result: :{color}[{label}]  ·  P(pneumonia) = {prob:.1%}")
        st.progress(prob)
        st.caption(f"{title}. Probabilities are not calibrated: the model is overconfident "
                   "and usually shows values near 0% or 100%, even when it is wrong."
                   "Its probabilities are not calibrated.")

        xray_col, heat_col = st.columns(2)
        # Same 224x224 square as the heatmap, so the two images line up.
        xray_col.image(image.convert("L").resize((224, 224)), caption="X-ray",
                       width="stretch")
        heat_col.image(overlay, caption=f"Grad-CAM: evidence for {label}",
                       width="stretch")
        st.caption("Heatmap: red = regions that contributed most to the prediction, "
                   "blue = little or no contribution.")