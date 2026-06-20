"""
Stock Market Pulse — model training with MLflow tracking.

Trains the baseline Logistic Regression classifier (from the previous homework)
that predicts whether a stock will go UP (1) or DOWN (0) the next day, and logs
the whole experiment to MLflow:

  * Experiment creation        -> mlflow.set_experiment(...)
  * Parameters                 -> mlflow.log_param(...)
  * Metrics                    -> mlflow.log_metric(...)
  * Model logging              -> mlflow.sklearn.log_model(...)

The trained pipeline is also saved to models/model.pkl so the FastAPI service
can load it directly.
"""

from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stock_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"

# These are the input features the API will also expect, in this exact order.
FEATURES = ["Open", "High", "Low", "Close", "Volume", "MA5", "MA10"]
TARGET = "Target"

EXPERIMENT_NAME = "stock-market-pulse"

# Model hyper-parameters (logged to MLflow as parameters).
PARAMS = {
    "model_type": "LogisticRegression",
    "C": 1.0,
    "max_iter": 1000,
    "test_size": 0.2,
}


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python src/generate_data.py` first."
        )
    return pd.read_csv(DATA_PATH)


def time_based_split(df: pd.DataFrame, test_size: float):
    """Chronological split — never shuffle time-series data (no peeking ahead)."""
    split_idx = int(len(df) * (1 - test_size))
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]
    return X_train, X_test, y_train, y_test


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    X_train, X_test, y_train, y_test = time_based_split(df, PARAMS["test_size"])

    # Scaler + Logistic Regression in one pipeline so the API loads a single object.
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=PARAMS["C"], max_iter=PARAMS["max_iter"]),
            ),
        ]
    )

    # --- MLflow tracking -------------------------------------------------
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="logreg-baseline") as run:
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
        }

        # Parameters (at least one required by the assignment — we log several).
        mlflow.log_params(PARAMS)
        mlflow.log_param("n_features", len(FEATURES))
        mlflow.log_param("n_train", len(X_train))

        # Metrics (at least one required — we log four).
        mlflow.log_metrics(metrics)

        # Model logging — registers the trained sklearn pipeline as an artifact.
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            input_example=X_test.head(2),
        )

        # Also persist locally for the FastAPI service.
        joblib.dump(pipeline, MODEL_PATH)

        print("=" * 55)
        print(f"MLflow run_id : {run.info.run_id}")
        print(f"Experiment    : {EXPERIMENT_NAME}")
        print("-" * 55)
        for name, value in metrics.items():
            print(f"{name:>10} : {value:.4f}")
        print("-" * 55)
        print(f"Model saved   : {MODEL_PATH}")
        print("View UI with  : mlflow ui  (then open http://127.0.0.1:5000)")
        print("=" * 55)


if __name__ == "__main__":
    main()
