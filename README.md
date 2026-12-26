# Cardiovascular Disease Detection System

Manmeet Singh and [Sayan Upadhyay](https://github.com/saiyan66) developed this B.Tech final-year project at Gauhati University Institute of Science and Technology. The Flask app provides clinical risk estimates and classifies ECG images for educational use.

## Setup

Use Python 3.11 and run the commands from the repository root in a virtual environment.

```sh
python -m pip install -r requirements.txt
```

Download and extract the two datasets.

- Place [cardio_train.csv](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data) in `dataset/cardio_train.csv`. Use the original semicolon-delimited file.
- Extract the [ECG archive](https://www.kaggle.com/datasets/jayaprakashpondy/ecgimages) into `dataset/ecg_images/`. The loader accepts the original class folders inside `train` and `test`, or folders named `abnormal`, `history_mi`, `mi` and `normal`.

## Train and evaluate

```sh
python train_clinical.py
python train_cnn.py
```

The notebooks in `notebook/` use the same training functions. Each script prints a classification report and confusion matrix. The clinical script saves the fitted pipeline to `model/best_lr.pkl`. The ECG script saves the network to `model/cnn_model.keras`. Git ignores the datasets, these two generated models and the local virtual environment. The small ECG upload classifier ships with the project.

### Clinical model

The loader drops patient IDs and duplicate records before converting days to whole years. Training and Flask share the same feature order, units and validation rules. The adult input limits are 18–100 years, 100–250 cm, 30–300 kg, 70–250 mmHg systolic and 40–150 mmHg diastolic. Systolic pressure must exceed diastolic pressure. These limits filter the dataset for this experiment.

A stratified 80/20 split reserves the test set. Five-fold cross-validation selects the logistic regression regularization strength by ROC AUC. Each fold fits its own scaler using only its training rows.

### ECG upload check

Flask checks the file size, format and dimensions before reading the image. A binary logistic regression model then checks whether the distribution of horizontal and vertical edges resembles a complete ECG report. It uses the weights and validation cutoff in `model/ecg_filter.npz`. Unverified uploads receive HTTP 422 and skip the disease CNN. Reports from unfamiliar devices, cropped strips and photos taken at an angle may be rejected. Passing this check only indicates visual similarity to the training reports.

To retrain the filter, keep the ECG dataset in place and add unrelated PNG or JPEG images under `dataset/non_ecg/`. Run `python train_ecg_filter.py`. The bundled filter used these inputs.

- `photos/` contains every fourth JPEG in the sorted validation paths of [Imagenette 160 px](https://github.com/fastai/imagenette), starting with the first.
- `scans/` contains the images under `brain_tumor_dataset/` from [Brain MRI Images](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection).
- `screenshots/` contains the JPEGs from the [Screenshots Dataset](https://www.kaggle.com/datasets/patzold/screenshots-dataset).

The script adds 400 synthetic line charts, removes duplicate inputs and rejects contradictory labels. It uses the same positive split as the disease CNN. Small shifts augment only the training ECGs. The lower bound for the cutoff is the highest score among unrelated validation images, floored at zero. The upper bound is the fifth percentile of ECG validation scores. The script uses the midpoint. If the bounds overlap, training stops and preserves the existing filter.

### ECG disease model

The published archive contains 1,376 files, including 340 distinct images that appear in both supplied partitions. The loader combines the folders, deduplicates the resized RGB inputs and rejects conflicting labels. The resulting 491 images yield 313 training, 79 validation and 99 test examples. The split is stratified by class. The dataset lacks patient identifiers for verifying patient-level independence.

The CNN uses brightness and contrast variation during training, class weights, global average pooling and early stopping on validation loss. Its output order is abnormal heartbeat, history of myocardial infarction, myocardial infarction and normal. The test set contains only six myocardial infarction examples. Interpret the reported scores as exploratory results.

## Run the app

For local development, run `python app.py` and open http://127.0.0.1:5000. The app reads the filter on each upload and caches the two disease models after their first use. Restart the server after replacing a cached model.

If a model file or a prediction library fails to load, the affected request receives HTTP 503. Check the server log for the missing dependency. Restore the filter from the repository or retrain it. Rebuild missing disease models with the corresponding training script. The clinical form works independently of the ECG filter and CNN.

For a Linux or macOS deployment, run Gunicorn behind your reverse proxy.

```sh
gunicorn --bind 127.0.0.1:8000 --workers 1 --timeout 120 app:app
```

## Run the regression tests

```sh
python -m unittest discover -s tests -v
```

The tests exercise the bundled filter, feature alignment, class order, invalid inputs and failure handling. The disease models are mocked.
