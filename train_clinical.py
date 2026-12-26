import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clinical import FEATURES, MODEL_PATH, ROOT, valid_rows


def load_data():
    data = pd.read_csv(ROOT / "dataset" / "cardio_train.csv", sep=";")
    data = data[FEATURES + ["cardio"]].drop_duplicates()
    data["age"] = data["age"] // 365
    return data.loc[valid_rows(data) & data["cardio"].isin([0, 1])]


def train(data):
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data["cardio"], test_size=0.2, stratify=data["cardio"], random_state=42
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    search = GridSearchCV(
        pipeline, {"classifier__C": [0.001, 0.01, 0.1, 1, 10]}, scoring="roc_auc", cv=5
    )
    search.fit(x_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(x_test)
    print(f"Training rows {len(x_train)}, test rows {len(x_test)}")
    print(search.best_params_)
    print(classification_report(y_test, predictions, digits=4))
    print(confusion_matrix(y_test, predictions))
    print("Test ROC AUC", roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    train(load_data())
