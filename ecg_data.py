import hashlib

import numpy as np
from sklearn.model_selection import train_test_split

from ecg import CLASSES, ROOT, read_image

FOLDERS = {
    "ECG Images of Patient that have abnormal heartbeat (233x12=2796)": "abnormal",
    "ECG Images of Patient that have History of MI (172x12=2064)": "history_mi",
    "ECG Images of Myocardial Infarction Patients (240x12=2880)": "mi",
    "Normal Person ECG Images (284x12=3408)": "normal",
}


def load_data():
    directory = ROOT / "dataset" / "ecg_images"
    images = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        name = FOLDERS.get(path.parent.name, path.parent.name)
        if name not in CLASSES:
            raise ValueError(f"Unknown ECG class folder {path.parent}")
        label = CLASSES.index(name)
        pixels = read_image(path)
        digest = hashlib.sha256(pixels).digest()
        if digest in images and images[digest][1] != label:
            raise ValueError(f"Conflicting labels for {path}")
        images[digest] = (pixels, label)
    if {label for _, label in images.values()} != set(range(len(CLASSES))):
        raise ValueError("Each ECG class must contain images.")
    pixels, labels = zip(*images.values())
    return np.stack(pixels), np.array(labels)


def split_data(images, labels):
    train_x, test_x, train_y, test_y = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=42
    )
    train_x, val_x, train_y, val_y = train_test_split(
        train_x, train_y, test_size=0.2, stratify=train_y, random_state=42
    )
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)
