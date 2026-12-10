
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_calls"
]

CATEGORICAL_FEATURES = [
    "contract",
    "internet_service",
    "payment_method",
    "paperless_billing"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"


def train_model(df):
    """Train and evaluate a customer churn classifier."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    required = FEATURES + [TARGET]

    if not set(required).issubset(df.columns):
        raise ValueError("Dataset is missing required columns.")

    if df[required].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Churn target must contain only 0 and 1.")

    if df[TARGET].nunique() != 2:
        raise ValueError("Both churn classes are required.")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessing = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        )
    ])

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=4,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ),
        "test_size": len(y_test)
    }

    return pipeline, metrics


def predict_customer(model, customer):
    """Return churn prediction and churn probability."""

    data = pd.DataFrame([customer], columns=FEATURES)

    probability = float(
        model.predict_proba(data)[0][1]
    )

    prediction = int(
        model.predict(data)[0]
    )

    if probability >= 0.70:
        risk = "High"
    elif probability >= 0.40:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "prediction": prediction,
        "probability": probability,
        "risk": risk
    }
