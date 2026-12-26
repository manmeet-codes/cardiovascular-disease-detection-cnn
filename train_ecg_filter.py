import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ecg import FILTER_PATH, IMAGE_SIZE, ROOT, read_image, trace_features
from ecg_data import load_data, split_data


def chart_examples():
    rng = np.random.default_rng(42)
    width, height = IMAGE_SIZE
    for _ in range(400):
        chart = Image.new("RGB", IMAGE_SIZE, "white")
        draw = ImageDraw.Draw(chart)
        spacing = int(rng.integers(4, 20))
        for x in range(0, width, spacing):
            draw.line((x, 0, x, height), fill="#dddddd")
        for y in range(0, height, spacing):
            draw.line((0, y, width, y), fill="#dddddd")
        rows = int(rng.integers(1, 7))
        for row in range(rows):
            count = int(rng.integers(10, width))
            x = np.linspace(0, width - 1, count)
            y = (row + rng.uniform(0.1, 0.9, count)) * height / rows
            draw.line(list(zip(x, y)), fill="black")
        yield np.asarray(chart)


def load_negatives(positives):
    positive_hashes = {hashlib.sha256(image).digest() for image in positives}
    features = {}

    def add(pixels):
        key = hashlib.sha256(pixels).digest()
        if key in positive_hashes:
            raise ValueError("An ECG training image was also supplied as a negative.")
        if key not in features:
            features[key] = trace_features(pixels)

    for path in sorted((ROOT / "dataset" / "non_ecg").rglob("*")):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            add(read_image(path))
    if not features:
        raise ValueError("Place non-ECG training images in dataset/non_ecg before training.")
    for chart in chart_examples():
        add(chart)
    return np.stack(list(features.values()))


def save_filter(weights, cutoff):
    FILTER_PATH.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=FILTER_PATH.parent) as directory:
        temporary = Path(directory) / FILTER_PATH.name
        np.savez_compressed(temporary, weights=weights, cutoff=cutoff)
        temporary.replace(FILTER_PATH)


def training_features(images):
    rng = np.random.default_rng(42)
    features = []
    for pixels in images:
        features.append(trace_features(pixels))
        padded = np.pad(pixels, ((5, 5), (5, 5), (0, 0)), mode="edge")
        for _ in range(4):
            x, y = rng.integers(0, 11, size=2)
            shifted = padded[y:y + pixels.shape[0], x:x + pixels.shape[1]]
            features.append(trace_features(shifted))
    return np.stack(features)


def train():
    images, labels = load_data()
    training, validation, test = split_data(images, labels)
    train_pos = training_features(training[0])
    val_pos = np.stack([trace_features(image) for image in validation[0]])
    test_pos = np.stack([trace_features(image) for image in test[0]])
    negatives = load_negatives(images)
    train_neg, test_neg = train_test_split(negatives, test_size=0.2, random_state=42)
    train_neg, val_neg = train_test_split(train_neg, test_size=0.2, random_state=42)
    x = np.concatenate([train_pos, train_neg])
    y = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))])
    model = LogisticRegression(class_weight="balanced", fit_intercept=False, max_iter=1000)
    model.fit(x, y)
    weights = model.coef_[0]
    negative_limit = max(0, (val_neg @ weights).max())
    positive_limit = np.percentile(val_pos @ weights, 5)
    if negative_limit >= positive_limit:
        raise ValueError("Insufficient separation on validation data. Check labels and training coverage.")
    cutoff = (negative_limit + positive_limit) / 2
    print(f"Training on {len(training[0])} ECGs and {len(train_neg)} negatives")
    print(f"Validation margins {negative_limit:.3f} to {positive_limit:.3f}, cutoff {cutoff:.3f}")
    print("Test ECGs rejected", np.count_nonzero(test_pos @ weights <= cutoff), "of", len(test_pos))
    print("Test non-ECGs accepted", np.count_nonzero(test_neg @ weights > cutoff), "of", len(test_neg))
    save_filter(weights, cutoff)


if __name__ == "__main__":
    train()
