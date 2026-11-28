
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.preprocessing import load_and_prepare_data


MODEL_PATH = "models/best_model.pkl"


def explain_prediction(sensor_data):

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Prepare input
    input_df = pd.DataFrame([sensor_data])

    # Get fitted preprocessing pipeline
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    # Transform input
    transformed_input = preprocessor.transform(input_df)

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create SHAP explainer
    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(transformed_input)

    # Handle binary classification output
    if isinstance(shap_values, list):
        values = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        values = shap_values[0, :, 1]
    else:
        values = shap_values[0]

    # Create feature importance dataframe
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": values
    })

    importance_df["Absolute Importance"] = (
        importance_df["SHAP Value"].abs()
    )

    importance_df = importance_df.sort_values(
        "Absolute Importance",
        ascending=False
    )

    return importance_df


def create_explanation_chart(importance_df):

    fig, ax = plt.subplots(figsize=(9, 5))

    plot_data = importance_df.head(8).sort_values(
        "SHAP Value"
    )

    ax.barh(
        plot_data["Feature"],
        plot_data["SHAP Value"]
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title("SHAP Feature Impact")
    ax.set_xlabel("Impact on model output")

    plt.tight_layout()

    return fig
