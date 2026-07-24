"""
train.py
--------
Entry point script for a SageMaker Training Job. SageMaker copies this
script into the training container and invokes it with hyperparameters
and data-channel paths injected as environment variables / CLI args.

This example trains a simple scikit-learn classifier on tabular data
stored in S3, but the same structure (argparse + SM_* env vars) applies
regardless of which framework you use (PyTorch, XGBoost, etc.).
"""

import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


def parse_args():
    parser = argparse.ArgumentParser()

    # Hyperparameters passed in by the SageMaker Estimator
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--target_column", type=str, default="label")

    # SageMaker injects these paths automatically as env vars
    parser.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "./model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "./data"))

    return parser.parse_args()


def load_training_data(train_dir: str, target_column: str):
    """Loads all CSV files in the training channel directory and concatenates them."""
    csv_files = [
        os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith(".csv")
    ]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in training channel: {train_dir}")

    df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)

    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def main():
    args = parse_args()

    X, y = load_training_data(args.train, args.target_column)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, average="weighted")
    print(f"Validation accuracy: {acc:.4f}")
    print(f"Validation F1 (weighted): {f1:.4f}")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    print(f"Model artifact saved to {args.model_dir}/model.joblib")


if __name__ == "__main__":
    main()
