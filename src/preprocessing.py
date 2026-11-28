
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = "data/ai4i2020.csv"


def load_and_prepare_data():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Select useful input features
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    X = df[feature_columns]
    y = df["Machine failure"]

    # Separate categorical and numerical columns
    categorical_features = ["Type"]

    numerical_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, preprocessor = (
        load_and_prepare_data()
    )

    print("Data preprocessing successful!")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training failures:", y_train.sum())
    print("Testing failures:", y_test.sum())
    print("Features:", list(X_train.columns))
