"""Data loading for the chest X-ray pneumonia dataset.

Shared by train.py, evaluate.py and the demo app, so every script
loads and preprocesses images exactly the same way.
"""
import os

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["NORMAL", "PNEUMONIA"]          # index 0 = NORMAL, 1 = PNEUMONIA
IMG_EXTENSIONS = (".jpeg", ".jpg", ".png")

# ImageNet statistics: the pretrained ResNet expects inputs normalized this way
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Train: light random augmentation so the model sees slightly different
# versions of each image every epoch (fights overfitting).
# No horizontal flip: it would put the heart on the wrong side.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Val / test / demo: deterministic, no randomness, so results are repeatable.
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def list_samples(split_dir):
    """Return a list of (image_path, label) for one folder such as chest_xray/train."""
    samples = []
    for label, class_name in enumerate(CLASSES):
        class_dir = os.path.join(split_dir, class_name)
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(IMG_EXTENSIONS):   # skips .DS_Store and other junk
                samples.append((os.path.join(class_dir, name), label))
    return samples


def patient_id(path):
    """Extract the patient ID from a file name.

    PNEUMONIA: person1_bacteria_1.jpeg      -> person1
    NORMAL:    IM-0115-0001.jpeg            -> IM-0115
               NORMAL2-IM-1427-0001.jpeg    -> NORMAL2-IM-1427
    """
    name = os.path.splitext(os.path.basename(path))[0]
    if name.startswith("person"):
        return name.split("_")[0]
    return name.rsplit("-", 1)[0]


def patient_split(samples, val_fraction=0.15, seed=42):
    """Split samples into train / val so that no patient appears in both,
    while keeping the NORMAL/PNEUMONIA ratio similar in both parts."""
    labels = [label for _, label in samples]
    groups = [patient_id(path) for path, _ in samples]
    n_splits = round(1 / val_fraction)                 # 0.15 -> 7 folds, keep 1 as val
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(samples, labels, groups))
    return [samples[i] for i in train_idx], [samples[i] for i in val_idx]


class PneumoniaDataset(Dataset):
    """Loads images lazily: stores paths, opens each image only when requested."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")      # grayscale -> 3 channels for ResNet
        if self.transform:
            image = self.transform(image)
        return image, label