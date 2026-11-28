
import os
import json
import joblib

import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    average_precision_score
)

from xgboost import XGBClassifier

from src.preprocessing import load_and_prepare_data


def train_models():

    print("\nLoading dataset...")

    X_train, X_test, y_train, y_test, preprocessor = (
        load_and_prepare_data()
    )

    # Create a validation set from training data.
    # Keep the test set untouched for final evaluation.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    print("Training records:", len(X_fit))
    print("Validation records:", len(X_val))

    failure_weight = (y_fit == 0).sum() / (y_fit == 1).sum()

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=failure_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])

        pipeline.fit(X_fit, y_fit)

        predictions = pipeline.predict(X_val)
        probabilities = pipeline.predict_proba(X_val)[:, 1]

        accuracy = accuracy_score(y_val, predictions)
        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )
        pr_auc = average_precision_score(
            y_val, probabilities
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "PR AUC": pr_auc
        })

        trained_models[name] = pipeline

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("PR AUC:", round(pr_auc, 4))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_val, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_val,
            predictions,
            zero_division=0
        ))

    # Compare models using validation F1 score
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(best_model, "models/best_model.pkl")

    results_df.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    with open("reports/best_model.json", "w") as file:
        json.dump({
            "best_model": best_model_name,
            "selection_metric": "Validation F1 Score"
        }, file, indent=4)

    print("\nBest model:", best_model_name)
    print("Model saved: models/best_model.pkl")
    print("Comparison saved: reports/model_comparison.csv")


if __name__ == "__main__":
    train_models()
