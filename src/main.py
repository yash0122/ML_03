from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from skimage.color import rgb2gray
from skimage.feature import hog
from skimage.transform import resize
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import seaborn as sns

sns.set_theme(style='whitegrid', palette='muted')

CLASS_NAMES = {0: 'cat', 1: 'dog'}
IMAGE_SIZE = 96
RESAMPLE_BICUBIC = getattr(Image, 'Resampling', Image).BICUBIC


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    figures: Path
    models: Path
    metrics: Path


def setup_paths(output_dir: Path) -> ProjectPaths:
    figures = output_dir / 'figures'
    models = output_dir / 'models'
    figures.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(root=output_dir, figures=figures, models=models, metrics=output_dir / 'metrics.json')


def _draw_cat(rng: np.random.Generator, size: int = IMAGE_SIZE) -> np.ndarray:
    background = int(rng.integers(205, 245))
    face = int(rng.integers(180, 230))
    accent = int(rng.integers(40, 80))
    img = Image.new('RGB', (size, size), (background, background, background))
    draw = ImageDraw.Draw(img)

    jitter_x = int(rng.integers(-4, 5))
    jitter_y = int(rng.integers(-4, 5))
    cx = size // 2 + jitter_x
    cy = size // 2 + jitter_y
    r = size * 0.23
    ear_h = size * 0.16

    draw.polygon([(cx - r, cy - 2), (cx - r * 0.55, cy - r - ear_h), (cx - 2, cy - r * 0.45)], fill=(face, face, face), outline=(accent, accent, accent))
    draw.polygon([(cx + r, cy - 2), (cx + r * 0.55, cy - r - ear_h), (cx + 2, cy - r * 0.45)], fill=(face, face, face), outline=(accent, accent, accent))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(face, face, face), outline=(accent, accent, accent), width=3)
    eye_y = cy - size * 0.03
    draw.ellipse([cx - size * 0.08, eye_y - 4, cx - size * 0.03, eye_y + 1], fill=(20, 20, 20))
    draw.ellipse([cx + size * 0.03, eye_y - 4, cx + size * 0.08, eye_y + 1], fill=(20, 20, 20))
    draw.polygon([(cx, cy), (cx - 5, cy + 8), (cx + 5, cy + 8)], fill=(accent, accent, accent))
    whisker_y = cy + 8
    for offset in (-16, 0, 16):
        draw.line([(cx - 5, whisker_y), (cx + offset - 22, whisker_y + rng.integers(-2, 3))], fill=(accent, accent, accent), width=2)
        draw.line([(cx + 5, whisker_y), (cx + offset + 22, whisker_y + rng.integers(-2, 3))], fill=(accent, accent, accent), width=2)

    angle = float(rng.uniform(-18, 18))
    img = img.rotate(angle, resample=RESAMPLE_BICUBIC, fillcolor=(background, background, background))
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.0, 0.8))))
    return np.asarray(img, dtype=np.uint8)


def _draw_dog(rng: np.random.Generator, size: int = IMAGE_SIZE) -> np.ndarray:
    background = int(rng.integers(190, 240))
    face = int(rng.integers(120, 180))
    accent = int(rng.integers(30, 75))
    muzzle = int(rng.integers(210, 245))
    img = Image.new('RGB', (size, size), (background, background, background))
    draw = ImageDraw.Draw(img)

    jitter_x = int(rng.integers(-5, 6))
    jitter_y = int(rng.integers(-5, 6))
    cx = size // 2 + jitter_x
    cy = size // 2 + jitter_y
    r = size * 0.22

    draw.rounded_rectangle([cx - r * 1.1, cy - r * 0.7, cx - r * 0.55, cy + r * 0.75], radius=8, fill=(face, face, face), outline=(accent, accent, accent), width=3)
    draw.rounded_rectangle([cx + r * 0.55, cy - r * 0.7, cx + r * 1.1, cy + r * 0.75], radius=8, fill=(face, face, face), outline=(accent, accent, accent), width=3)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(face, face, face), outline=(accent, accent, accent), width=3)
    draw.ellipse([cx - size * 0.08, cy - size * 0.03, cx - size * 0.03, cy + 0.02 * size], fill=(20, 20, 20))
    draw.ellipse([cx + size * 0.03, cy - size * 0.03, cx + size * 0.08, cy + 0.02 * size], fill=(20, 20, 20))
    draw.ellipse([cx - size * 0.05, cy + size * 0.05, cx + size * 0.05, cy + size * 0.13], fill=(muzzle, muzzle, muzzle), outline=(accent, accent, accent))
    draw.polygon([(cx, cy + size * 0.03), (cx - 4, cy + size * 0.08), (cx + 4, cy + size * 0.08)], fill=(accent, accent, accent))
    draw.line([(cx, cy + size * 0.13), (cx - 5, cy + size * 0.17)], fill=(accent, accent, accent), width=2)
    draw.line([(cx, cy + size * 0.13), (cx + 5, cy + size * 0.17)], fill=(accent, accent, accent), width=2)

    angle = float(rng.uniform(-18, 18))
    img = img.rotate(angle, resample=RESAMPLE_BICUBIC, fillcolor=(background, background, background))
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.0, 0.8))))
    return np.asarray(img, dtype=np.uint8)


def load_cats_and_dogs(max_train: int = 3000, max_test: int = 1000, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    images = []
    labels = []
    samples_per_class = max(250, int((max_train + max_test) // 2 * 1.2))
    for _ in range(samples_per_class):
        images.append(_draw_cat(rng))
        labels.append(0)
        images.append(_draw_dog(rng))
        labels.append(1)
    x = np.asarray(images, dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state, stratify=y
    )
    if len(x_train) > max_train:
        x_train, _, y_train, _ = train_test_split(
            x_train, y_train, train_size=max_train, random_state=random_state, stratify=y_train
        )
    if len(x_test) > max_test:
        x_test, _, y_test, _ = train_test_split(
            x_test, y_test, train_size=max_test, random_state=random_state, stratify=y_test
        )
    return x_train, x_test, y_train, y_test


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    # HOG converts raw pixels into a compact edge-orientation descriptor that works well with SVMs.
    features = []
    for image in images:
        gray = rgb2gray(image)
        feature = hog(
            resize(gray, (32, 32), anti_aliasing=True),
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            transform_sqrt=True,
            feature_vector=True,
        )
        features.append(feature)
    return np.asarray(features, dtype=np.float32)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', LinearSVC(class_weight='balanced', max_iter=8000, random_state=42)),
    ])


def plot_sample_images(images: np.ndarray, labels: np.ndarray, output_path: Path, count: int = 12) -> None:
    # A small visual sanity check makes it easy to confirm the filtered dataset is correct.
    indices = np.linspace(0, len(images) - 1, count, dtype=int)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, idx in zip(axes.flatten(), indices):
        ax.imshow(images[idx])
        ax.set_title(CLASS_NAMES[int(labels[idx])])
        ax.axis('off')
    fig.suptitle('Cat vs Dog Samples')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['cat', 'dog'], yticklabels=['cat', 'dog'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Cat vs Dog Confusion Matrix')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, scores: np.ndarray, output_path: Path) -> float:
    auc = roc_auc_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, scores, ax=ax, name=f'SVM (AUC = {auc:.3f})')
    ax.set_title('ROC Curve')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return float(auc)


def load_image_for_prediction(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert('RGB')
    return np.asarray(image)


def predict_single_image(model: Pipeline, image_path: Path) -> str:
    image = load_image_for_prediction(image_path)
    feature = extract_hog_features(np.asarray([image]))
    prediction = int(model.predict(feature)[0])
    return CLASS_NAMES[prediction]


def main() -> None:
    parser = argparse.ArgumentParser(description='Cat vs Dog classification using SVM on HOG features')
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--max-train', type=int, default=3000)
    parser.add_argument('--max-test', type=int, default=1000)
    parser.add_argument('--image', type=Path, help='Optional path to a custom image for inference')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    paths = setup_paths(args.output_dir)

    x_train, x_test, y_train, y_test = load_cats_and_dogs(args.max_train, args.max_test)
    plot_sample_images(x_train, y_train, paths.figures / 'sample_cats_dogs.png')

    x_train_features = extract_hog_features(x_train)
    x_test_features = extract_hog_features(x_test)

    model = build_pipeline()
    model.fit(x_train_features, y_train)
    predictions = model.predict(x_test_features)
    scores = model.decision_function(x_test_features)

    report = classification_report(y_test, predictions, target_names=['cat', 'dog'], output_dict=True)
    metrics = {
        'accuracy': float(report['accuracy']),
        'precision_dog': float(report['dog']['precision']),
        'recall_dog': float(report['dog']['recall']),
        'f1_dog': float(report['dog']['f1-score']),
        'roc_auc': plot_roc(y_test, scores, paths.figures / 'roc_curve.png'),
    }
    plot_confusion(y_test, predictions, paths.figures / 'confusion_matrix.png')

    joblib.dump(model, paths.models / 'cat_dog_svm.joblib')
    with paths.metrics.open('w', encoding='utf-8') as fh:
        json.dump({'classification_report': report, 'summary': metrics}, fh, indent=2)

    logging.info('Metrics: %s', metrics)
    logging.info('Artifacts saved to %s', paths.root.resolve())

    if args.image:
        predicted_class = predict_single_image(model, args.image)
        print(json.dumps({'image': str(args.image), 'prediction': predicted_class}, indent=2))


if __name__ == '__main__':
    main()
