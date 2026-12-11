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

All metrics are measured on the held-out test set (624 images: 234 NORMAL, 390 PNEUMONIA), which was used only once, after training. 95% confidence intervals come from 1,000 bootstrap resamples.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 0.880 | [0.856, 0.905] |
| Recall (sensitivity) | 0.992 | [0.982, 1.000] |
| Specificity | 0.692 | [0.633, 0.755] |
| Precision | 0.843 | [0.812, 0.878] |
| F1 | 0.912 | [0.893, 0.933] |
| ROC-AUC | 0.979 | [0.968, 0.988] |

Baseline: always predicting PNEUMONIA gives 0.625 accuracy.

**What the model does well:** it misses almost no pneumonia cases (3 out of 390), and it ranks patients very well: in 97.9% of random sick/healthy pairs, the sick patient gets the higher score.

**Where it fails:** nearly all errors are false alarms. 72 of the 234 healthy X-rays are flagged as pneumonia. Since ranking is strong (AUC 0.98) but specificity is low at the default 0.5 threshold, the issue is mostly where the threshold sits for this test data, not the model's ability to separate the classes.

**Validation vs. test:** the model reaches about 99% accuracy on the validation set (unseen patients from the training folder) but 88% on the test set. The test folder comes from a slightly different distribution than the training folder, a known property of this dataset, and the model's scores for healthy patients shift upward on it.

<p float="left">
  <img src="results/assets/confusion_matrix.png" width="48%" />
  <img src="results/assets/roc_curve.png" width="45%" />
</p>

Training and validation loss per epoch (the saved model is the epoch with the lowest validation loss):

<img src="results/assets/training_curves.png" width="60%" />

## Limitations

- **Distribution shift:** performance drops from validation to test, mostly through false alarms (specificity 0.69). A model like this needs evaluation on data from the setting where it would actually be used.
- **Untuned threshold:** the default 0.5 threshold was kept. Choosing a better trade-off between missed cases and false alarms would need data resembling deployment conditions; tuning it on the test set would make the reported results optimistic.
- **Narrow data:** all images are pediatric X-rays from a single hospital, so performance on adults or other hospitals is unknown.
- **Small test set:** 234 normal images only, hence the wide confidence interval on specificity.
- **Not a medical device:** this is a DL project.

### Where the model looks (Grad-CAM)

Grad-CAM highlights the image regions whose features contributed most to the model's decision. Top row: original X-ray. Bottom row: evidence for the predicted class (red = strongest within each image).

<img src="results/assets/gradcam.png" width="90%" />

How to read them: X-rays are displayed facing the patient, so the patient's right is on the image's left (the "R" marker). Air-filled lungs appear dark; pneumonia fills the air spaces with fluid, which shows as whiter, hazy areas.

- **Correct pneumonia:** the evidence sits on the patient's right lung, which is visibly hazier than the dark lungs of the normal examples, consistent with a consolidation. Some heat also falls outside the body along the image border.
- **Correct normal:** part of the evidence comes from clear upper lung, but most of it comes from the bottom of the image, around the diaphragm and upper abdomen, outside the lungs. The model may rely on features unrelated to the lungs, a possible shortcut worth investigating.
- **False positive:** the evidence for pneumonia concentrates in the patient's left lower lung, along the heart border and near the diaphragm, where overlapping structures appear denser.

These are individual examples, not a systematic analysis.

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