# Pneumonia Detection from Chest X-Rays

A deep learning model that classifies chest X-rays as **NORMAL** or **PNEUMONIA**, built with **PyTorch** by fine-tuning a pretrained **ResNet18** CNN.

The focus of this project is a sound ML methodology: leakage-free validation, handling class imbalance, and evaluation that goes beyond accuracy.

## Data

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia): about 5,800 pediatric chest X-rays, labelled NORMAL or PNEUMONIA.

The dataset is not included in this repository. Download it and place it in `data/chest_xray/`.

## Method

**Model: transfer learning with PyTorch**
- ResNet18 pretrained on ImageNet (`torchvision.models`), with its final layer replaced by a 2-class head
- The whole network is fine-tuned with AdamW at a low learning rate (1e-4), to adapt the pretrained features without erasing them

**Data pipeline**
- Custom PyTorch `Dataset` with lazy image loading, batched with `DataLoader`
- Images resized to 224×224 and normalized with ImageNet statistics
- Light data augmentation on training images only (small rotations, shifts, zoom)

**Avoiding leakage**
- The official validation folder has only 16 images, so a new validation set (15%) is built from the training data
- The split is done **by patient**: several X-rays can come from the same person, and the same patient in train and validation would inflate the scores

**Class imbalance**
- The training data is about 3:1 PNEUMONIA to NORMAL
- A class-weighted cross-entropy loss stops the model from simply favoring the majority class

**Model selection**
- The weights are saved at the epoch with the lowest validation loss
- The test set is used only once, for the final evaluation

## Evaluation

The final model is evaluated on the held-out test set with:
- a confusion matrix
- recall (sensitivity), specificity, precision, F1 and ROC-AUC
- 95% confidence intervals estimated by bootstrap
- a comparison with a majority-class baseline

## Results

*Coming soon: test metrics, confusion matrix, ROC curve and Grad-CAM visualizations.*

## How to run

```bash
pip install -r requirements.txt
python src/train.py --data_dir data/chest_xray
python src/evaluate.py --data_dir data/chest_xray
```

`train.py` saves the best model to `outputs/`, and `evaluate.py` saves the figures to `assets/`.

## Project structure

```
src/
├── dataset.py    # Dataset class, transforms, patient-level split
├── train.py      # training loop and model selection
└── evaluate.py   # test metrics, confidence intervals, figures
```

## Limitations

- All images are pediatric X-rays from a single hospital, so performance on adults or other hospitals is unknown
- The test set is small (624 images), hence the confidence intervals
- This is a DL project, not a medical device