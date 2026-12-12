# CIFAR-10 Image Classification with Custom CNN

Complete end-to-end image classification pipeline using TensorFlow/Keras and a custom CNN trained on CIFAR-10.

## Project Structure

```text
image_classifier/
│
├── data/
├── output/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── saved_model/
│   └── cifar10_model.h5
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── trainer.py
│   └── evaluator.py
├── train.py
├── predict.py
├── web_app.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── config.py
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train.py
```

What training does:
- Downloads CIFAR-10 automatically.
- Applies normalization and augmentation.
- Trains a custom CNN with callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint).
- Saves:
  - best model to `saved_model/cifar10_model.h5`
  - training curves to `output/training_curves.png`
  - confusion matrix to `output/confusion_matrix.png`
  - classification report to `output/classification_report.txt`

## Results

The checked-in artifacts below are from an existing evaluation; training was not rerun for this update. The report evaluates the standard CIFAR-10 test split (10,000 images). The artifacts were last modified on **2026-04-30**; the original training run date was not separately recorded.

| Metric | Result |
|---|---:|
| Test accuracy | 80.58% |
| Macro precision | 81.14% |
| Macro recall | 80.58% |
| Macro F1-score | 80.36% |

![Training and validation curves](results/training_curves.png)

![CIFAR-10 confusion matrix](results/confusion_matrix.png)

The full per-class evaluation is in [`results/classification_report.txt`](results/classification_report.txt).

## Predict on a Single Image

```bash
python predict.py --image path/to/image.jpg
```

Example output:

```text
Top-3 predictions:
1. automobile — 91.3%
2. truck — 6.2%
3. ship — 1.8%
```

## Frontend (Detection + Segmentation)

Run:

```bash
python web_app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

What it does:
- Uploads your image from the browser.
- Detects objects with a pretrained segmentation model.
- Draws bounding boxes, class labels, and segmentation masks.
- Shows detected object labels with confidence scores.

## Sample Output Screenshots

The evaluation plots are included in `results/`.

