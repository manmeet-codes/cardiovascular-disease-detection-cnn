from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "cnn_model.keras"
FILTER_PATH = ROOT / "model" / "ecg_filter.npz"
LABELS = {"abnormal": "Abnormal", "history_mi": "History of MI", "mi": "MI", "normal": "Normal"}
CLASSES = tuple(LABELS)
IMAGE_SIZE = (256, 128)


def read_image(source):
    try:
        with Image.open(source, formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > 16_000_000 or getattr(image, "is_animated", False):
                raise ValueError("Use a single image of at most 16 megapixels.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, OverflowError):
        raise ValueError("Upload a readable PNG or JPEG image.") from None


def trace_features(pixels):
    gray = pixels.astype(np.float32).mean(axis=2)
    vertical, horizontal = np.gradient(gray)
    edges = np.stack([np.abs(vertical), np.abs(horizontal)])
    rows, columns = gray.shape
    blocks = edges.reshape(2, 16, rows // 16, 16, columns // 16).mean(axis=(2, 4)).ravel()
    return blocks / max(np.linalg.norm(blocks), 1.0)


def is_ecg(pixels):
    features = trace_features(pixels)
    with np.load(FILTER_PATH, allow_pickle=False) as model:
        weights = model["weights"]
        cutoff = model["cutoff"].item()
    if weights.shape != features.shape or not np.isfinite(weights).all():
        raise ValueError("Invalid ECG filter weights")
    if not 0 < cutoff < np.linalg.norm(weights):
        raise ValueError("Invalid ECG filter cutoff")
    return bool(features @ weights > cutoff)
