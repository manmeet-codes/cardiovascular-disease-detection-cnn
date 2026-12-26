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

The notebooks in `notebook/` use the same training functions. Each script prints a classification report and confusion matrix. The clinical script saves the fitted pipeline to `model/best_lr.pkl`. The ECG script saves the network to `model/cnn_model.keras`. Retrain both models after upgrading from the original implementation. Git ignores the datasets, generated models and local virtual environment.

### Clinical model

The loader drops patient IDs and duplicate records before converting days to whole years. Training and Flask share the same feature order, units and validation rules. The adult input limits are 18–100 years, 100–250 cm, 30–300 kg, 70–250 mmHg systolic and 40–150 mmHg diastolic. Systolic pressure must exceed diastolic pressure. These limits filter the dataset for this experiment.

A stratified 80/20 split reserves the test set. Five-fold cross-validation selects the logistic regression regularization strength by ROC AUC. Each fold fits its own scaler using only its training rows.

### ECG model

The published archive contains 1,376 files, including 340 distinct images that appear in both supplied partitions. The loader combines the folders, deduplicates the resized RGB inputs and rejects conflicting labels. The resulting 491 images yield 313 training, 79 validation and 99 test examples. The split is stratified by class. The dataset lacks patient identifiers for verifying patient-level independence.

The CNN uses brightness and contrast variation during training, class weights, global average pooling and early stopping on validation loss. Its output order is abnormal heartbeat, history of myocardial infarction, myocardial infarction and normal. The test set contains only six myocardial infarction examples. Interpret the reported scores as exploratory results.

## Run the app

For local development, run `python app.py` and open http://127.0.0.1:5000. The app loads each model on its first prediction request. Restart the server after retraining.

For a Linux or macOS deployment, run Gunicorn behind your reverse proxy.

```sh
gunicorn --bind 127.0.0.1:8000 --workers 1 --timeout 120 app:app
```

## Run the regression tests

```sh
python -m unittest discover -s tests -v
```

The tests use mock models to check feature alignment, class order, image dimensions and invalid requests.
