# Report: PRODIGY_ML_03 - Cat vs Dog Classification using SVM

## Objective
Build a two-class image classifier that distinguishes cats from dogs with a classical machine learning approach.

## Dataset and Preprocessing
The project generates a synthetic cat-and-dog dataset locally so the repository does not depend on network downloads. Images are generated with simple shape cues, then converted into flattened pixel features.

## Feature Engineering
The model uses normalized pixel intensity vectors as compact feature representations.

## Model Training
A linear SVM is trained on standardized features.

## Evaluation Metrics
Accuracy, precision, recall, F1-score, and ROC AUC are reported on a held-out test set.

## Visualizations
The project generates a sample image grid, a confusion matrix, and an ROC curve.

## Conclusion
The repo provides a simple, explainable, and fully runnable computer vision baseline.

## Future Improvements
Use a real cat-vs-dog dataset, compare kernels, and add a CNN baseline for stronger performance.
