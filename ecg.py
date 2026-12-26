from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "cnn_model.keras"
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
