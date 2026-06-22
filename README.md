# PRODIGY_ML_03 - Cat vs Dog Classification using SVM

This project builds a fully local cat-vs-dog classifier using synthetic image generation, Histogram of Oriented Gradients features, and a linear SVM.

## What This Project Does

- Generates a reproducible synthetic image dataset
- Extracts HOG-style shape features from each image
- Trains a linear SVM classifier
- Evaluates accuracy, precision, recall, F1, and ROC AUC
- Produces sample, confusion-matrix, and ROC visualizations

## Dataset

The repository does not depend on external downloads. It creates its own demo cat and dog image set so the project is always executable.

## Setup

1. Create and activate a Python virtual environment.
1. Install dependencies with `pip install -r requirements.txt`.
1. Run `python src/main.py --output-dir artifacts`.

## Run

```bash
python src/main.py --output-dir artifacts
```

## Outputs

- `artifacts/figures/sample_cats_dogs.png`
- `artifacts/figures/confusion_matrix.png`
- `artifacts/figures/roc_curve.png`
- `artifacts/models/cat_dog_svm.joblib`
- `artifacts/metrics.json`

## Conclusions

The project demonstrates a strong classical computer-vision baseline that is easy to explain, fast to run, and suitable for a public internship submission.

## Future Improvements

- Replace the synthetic dataset with a real image dataset
- Add an RBF kernel comparison
- Add a CNN baseline for performance comparison
