
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import load_and_prepare_data


def evaluate_model():

    print("\nLoading test dataset...")

    X_train, X_test, y_train, y_test, _ = (
        load_and_prepare_data()
    )

    print("Loading saved XGBoost model...")

    model = joblib.load("models/best_model.pkl")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "PR AUC": average_precision_score(
            y_test, probabilities
        )
    }

    print("\n========== TEST RESULTS ==========")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f} ({value * 100:.2f}%)")

    print("\nConfusion Matrix:")
    matrix = confusion_matrix(y_test, predictions)
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    os.makedirs("reports", exist_ok=True)

    with open("reports/test_results.json", "w") as file:
        json.dump(results, file, indent=4)

    pd.DataFrame(
        matrix,
        index=["Actual No Failure", "Actual Failure"],
        columns=["Predicted No Failure", "Predicted Failure"]
    ).to_csv("reports/confusion_matrix.csv")

    print("\nTest results saved successfully!")


if __name__ == "__main__":
    evaluate_model()
