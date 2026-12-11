"""Grad-CAM: show which regions of an X-ray drove the model's prediction.

Usage:
    python3 src/gradcam.py --data_dir chest_xray

Picks 3 test images (a correctly detected pneumonia, a correctly cleared normal,
and a false positive), computes a heatmap for each, and saves them side by side
in results/assets/gradcam.png.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import CLASSES, IMG_EXTENSIONS, eval_transform
from train import build_model


class GradCAM:
    """Computes Grad-CAM heatmaps from one convolutional layer of a model."""

    def __init__(self, model, layer):
        self.model = model
        self.activations = None   # output of `layer`: [1, 512, 7, 7]
        self.gradients = None     # gradient of the score w.r.t. that output: same shape
        # A forward hook: PyTorch calls _save every time `layer` produces an output.
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.activations = output
        # Ask autograd to also hand us this tensor's gradient during backward().
        # Under torch.no_grad() (plain predictions) there is no gradient to catch, so skip.
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, "gradients", grad))

    def __call__(self, x):
        """x: one preprocessed image, shape [1, 3, 224, 224].
        Returns (heatmap [224, 224] with values in 0..1, P(PNEUMONIA), predicted class).
        The heatmap explains the PREDICTED class: where the evidence for the
        model's own decision comes from."""
        self.model.zero_grad()
        logits = self.model(x)                       # forward pass, fills self.activations
        prob = torch.softmax(logits, dim=1)[0, 1].item()
        pred = logits.argmax(1).item()
        other = 1 - pred

        # The decision only depends on the gap between the two scores,
        # so we explain "predicted class score minus the other class score".
        score = logits[0, pred] - logits[0, other]
        score.backward()                             # fills self.gradients

        # One importance weight per feature map: average its gradient over the 7x7 grid.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # [1, 512, 1, 1]
        # Weighted sum of the 512 maps, keeping only evidence FOR pneumonia (ReLU).
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # [1, 1, 7, 7]
        # Upscale 7x7 -> 224x224 so it can be laid over the image.
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)          # scale to 0..1
        return cam.numpy(), prob, pred


def find_example(model, folder, true_label, wanted_pred):
    """Return the first image in `folder` whose prediction equals wanted_pred."""
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMG_EXTENSIONS):
            continue
        path = os.path.join(folder, name)
        x = eval_transform(Image.open(path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():                        # just predicting here: no gradients needed
            pred = model(x).argmax(1).item()
        if pred == wanted_pred:
            return path, true_label
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="chest_xray")
    parser.add_argument("--model", default="results/outputs/best_model.pth")
    parser.add_argument("--out", default="results/assets/gradcam.png")
    args = parser.parse_args()

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()          # BatchNorm in inference mode. NOT no_grad(): we need gradients.

    # layer4 = last convolutional block: last place where "where" is still known.
    gradcam = GradCAM(model, model.layer4)

    test_dir = os.path.join(args.data_dir, "test")
    cases = [
        ("Correct: pneumonia", find_example(model, os.path.join(test_dir, "PNEUMONIA"), 1, 1)),
        ("Correct: normal", find_example(model, os.path.join(test_dir, "NORMAL"), 0, 0)),
        ("False positive", find_example(model, os.path.join(test_dir, "NORMAL"), 0, 1)),
    ]
    cases = [(title, found) for title, found in cases if found is not None]

    # Row 1: the raw X-ray. Row 2: the same X-ray with the heatmap on top.
    fig, axes = plt.subplots(2, len(cases), figsize=(4 * len(cases), 8.4), squeeze=False)
    for col, (title, (path, true_label)) in enumerate(cases):
        image = Image.open(path).convert("RGB")
        cam, prob, pred = gradcam(eval_transform(image).unsqueeze(0))
        xray = image.convert("L").resize((224, 224))

        axes[0, col].imshow(xray, cmap="gray")
        axes[0, col].set_title(f"{title}\ntrue {CLASSES[true_label]}, "
                               f"P(pneumonia) = {prob:.2f}", fontsize=10)
        axes[1, col].imshow(xray, cmap="gray")
        axes[1, col].imshow(cam, cmap="jet", alpha=0.4)
        axes[1, col].set_title(f"Evidence for {CLASSES[pred]}", fontsize=10)
        for ax in axes[:, col]:
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=150)
    print("Saved", args.out)


if __name__ == "__main__":
    main()