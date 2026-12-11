"""Streamlit demo: upload a chest X-ray (or pick an example), get P(normal) / P(pneumonia)
and a Grad-CAM heatmap.

Run locally:  streamlit run app.py   (it opens the app in your browser)
"""
import os
import sys
import threading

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


# ---------------- Page ----------------
st.set_page_config(page_title="Pneumonia detection", layout="wide")
st.title("Pneumonia detection from chest X-rays")
st.markdown(
    "ResNet18 fine-tuned with PyTorch on pediatric chest X-rays. "
    "**Learning project, not a medical device.** "
    "[Code on GitHub](https://github.com/eddinenasri/pneumonia-xray-classifier)"
)
st.caption("Note: the model is overconfident, so it usually shows close to 0% or 100%, "
           "even when it is wrong. Its probabilities are not calibrated.")

gradcam, lock = load_model()

# Input: an uploaded file, or one of the example images.
examples = (sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith(IMG_EXTENSIONS))
            if os.path.isdir(EXAMPLES_DIR) else [])
uploaded = st.file_uploader("Upload a chest X-ray", type=["jpeg", "jpg", "png"])
choice = st.selectbox("...or pick an example", ["(none)"] + examples)

image = None
if uploaded is not None:
    image = Image.open(uploaded)
elif choice != "(none)":
    image = Image.open(os.path.join(EXAMPLES_DIR, choice))

if image is not None:
    prob, overlay = predict(image, gradcam, lock)
    label = CLASSES[int(prob >= 0.5)]

    st.subheader(f"Prediction: {label}")
    st.write(f"P(pneumonia) = {prob:.1%}  ·  P(normal) = {1 - prob:.1%}")
    st.progress(prob)                                   # bar filled to P(pneumonia)

    left, right = st.columns(2)
    left.image(image.convert("L"), caption="X-ray", width="stretch")
    right.image(overlay, caption=f"Grad-CAM: where the evidence for {label} comes from",
                width="stretch")