import hashlib

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

from ecg import CLASSES, IMAGE_SIZE, MODEL_PATH, ROOT, read_image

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


def build_model():
    model = tf.keras.Sequential([
        layers.Input(shape=(*IMAGE_SIZE[::-1], 3)),
        layers.Rescaling(1 / 255),
        layers.RandomContrast(0.1),
        layers.RandomBrightness(0.05, value_range=(0, 1)),
    ])
    for filters in (32, 64, 128):
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        model.add(layers.BatchNormalization(momentum=0.9))
        model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(len(CLASSES), activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(images, labels):
    tf.keras.utils.set_random_seed(42)
    training, validation, test = split_data(images, labels)
    print("Split sizes", [len(y) for _, y in (training, validation, test)])
    weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=training[1])
    model = build_model()
    model.summary()
    history = model.fit(
        *training,
        validation_data=validation,
        batch_size=16,
        epochs=40,
        class_weight=dict(enumerate(weights)),
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
            tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
        ],
        verbose=2,
    )
    predictions = model.predict(test[0], verbose=0).argmax(axis=1)
    print(classification_report(test[1], predictions, target_names=CLASSES, zero_division=0))
    print(confusion_matrix(test[1], predictions))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    return history


if __name__ == "__main__":
    train(*load_data())
