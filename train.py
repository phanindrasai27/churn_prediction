"""Train the churn model that app.py loads.

Reads customer_churn_large_dataset.xlsx, fits a preprocessing pipeline plus a
random forest, reports a held-out score, and writes random_forest_model.pkl.
The pickle is a build artefact and is not committed.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("customer_churn_large_dataset.xlsx")
MODEL_PATH = Path("random_forest_model.pkl")
TARGET = "Churn"
NUMERIC_FEATURES = ["Age", "Subscription_Length_Months", "Monthly_Bill", "Total_Usage_GB"]
CATEGORICAL_FEATURES = ["Gender", "Location"]


def load_data(path=DATA_PATH):
    """Read the churn dataset."""
    return pd.read_excel(path)


def build_pipeline(random_state=42):
    """Preprocessing plus the classifier, as one object the app can call."""
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(n_estimators=60, max_depth=12,
                                               min_samples_leaf=100, random_state=random_state, n_jobs=-1)),
    ])


def train(data, random_state=42, test_size=0.2):
    """Fit the pipeline on a split and return it with held-out scores."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = data[features]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    model = build_pipeline(random_state=random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    scores = {
        "accuracy": accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    return model, scores


def save(model, path=MODEL_PATH):
    """Write the fitted pipeline to a pickle."""
    with open(path, "wb") as handle:
        pickle.dump(model, handle)
    return path


def main():
    data = load_data()
    model, scores = train(data)
    path = save(model)
    print(f"rows: {scores['train_rows']} train, {scores['test_rows']} test")
    print(f"accuracy: {scores['accuracy']:.3f}")
    print(f"roc_auc: {scores['roc_auc']:.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
