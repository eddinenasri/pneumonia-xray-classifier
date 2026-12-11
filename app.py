"""Gradio demo: upload a chest X-ray, get P(normal) / P(pneumonia) and a Grad-CAM heatmap.

Run locally, from anywhere:  python app.py   (then open the link it prints)
"""
import os
import sys

import gradio as gr
import matplotlib
import numpy as np
import torch

# Folder containing this file (the project root). All paths are built from it,
# so the app works no matter which folder you launch it from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))      # lets Python find our modules in src/

from dataset import CLASSES, IMG_EXTENSIONS, eval_transform   # src/dataset.py
from gradcam import GradCAM                                   # src/gradcam.py
from train import build_model                                 # src/train.py

MODEL_PATH = os.path.join(BASE_DIR, "results", "outputs", "best_model.pth")
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")

# Load the model once, when the app starts (not at every prediction).
model = build_model(pretrained=False)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))   # GPU-trained -> CPU
model.eval()
gradcam = GradCAM(model, model.layer4)


def predict(image):
    """Called by Gradio for every uploaded image (a PIL image).
    Returns the class probabilities and the X-ray with its Grad-CAM overlay."""
    image = image.convert("RGB")
    x = eval_transform(image).unsqueeze(0)       # SAME preprocessing as validation/test
    cam, prob, _ = gradcam(x)                    # heatmap, P(pneumonia), predicted class

    # Overlay for display: 60% grayscale X-ray + 40% colored heatmap.
    xray = np.array(image.convert("L").resize((224, 224))) / 255.0
    heat = matplotlib.colormaps["jet"](cam)[..., :3]          # 0..1 values -> RGB colors
    overlay = 0.6 * np.stack([xray] * 3, axis=-1) + 0.4 * heat
    overlay = (overlay * 255).astype(np.uint8)

    probabilities = {CLASSES[0]: 1 - prob, CLASSES[1]: prob}
    return probabilities, overlay


# Clickable example images: every image file in examples/, if the folder exists.
examples = None
if os.path.isdir(EXAMPLES_DIR):
    files = sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith(IMG_EXTENSIONS))
    examples = [[os.path.join(EXAMPLES_DIR, f)] for f in files] or None

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Chest X-ray"),
    outputs=[gr.Label(label="Prediction"),
             gr.Image(label="Grad-CAM: where the evidence for the prediction comes from")],
    examples=examples,
    title="Pneumonia detection from chest X-rays",
    description=("ResNet18 fine-tuned with PyTorch on pediatric chest X-rays. "
                 "Deep Learning project, not a medical device. "
                 "Note: the model is overconfident, so it usually shows close to 0% or 100%, "
                 "even when it is wrong. Its probabilities are not yet calibrated. "
                 "Code: https://github.com/eddinenasri/pneumonia-xray-classifier"),
)

if __name__ == "__main__":
    demo.launch()