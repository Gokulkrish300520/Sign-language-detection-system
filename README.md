# Sign Language Detection

A simple pipeline to collect hand-sign images, build a dataset, train a classifier, and run inference.

## Project files

- collect_imgs.py: Capture and save labeled images for each class.
- create_dataset.py: Build a dataset file from collected images.
- train_classifier.py: Train a classifier and save the model.
- inference_classifier.py: Run real-time predictions using the trained model.
- data.pickle: Generated dataset file.
- model.p: Trained model file.

## Requirements

- Python 3.8+
- OpenCV
- NumPy
- scikit-learn

## Setup

1. Create a virtual environment and install dependencies.
2. Ensure a webcam is available.

Example install command:

- macOS/Linux: `python3 -m pip install opencv-python numpy scikit-learn`
- Windows: `py -m pip install opencv-python numpy scikit-learn`

## Usage

### 1) Collect images

Run the collector and capture samples per class label.

- `python3 collect_imgs.py`

### 2) Create the dataset

Build a dataset file from the collected images.

- `python3 create_dataset.py`

### 3) Train the model

Train and export the classifier.

- `python3 train_classifier.py`

### 4) Run inference

Start real-time inference with the trained model.

- `python3 inference_classifier.py`

## Notes

- The scripts expect a consistent folder structure for image storage. If you change folder names, update the paths in the scripts.
- If inference is inaccurate, collect more samples per class and retrain.

## Troubleshooting

- If the webcam cannot be opened, ensure no other app is using it and that OS permissions allow camera access.
- If `model.p` or `data.pickle` is missing, run the dataset creation and training steps again.
