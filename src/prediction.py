
import joblib
import pandas as pd


MODEL_PATH = "models/best_model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_machine_failure(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear
):

    model = load_model()

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    if probability >= 0.70:
        risk = "High"
    elif probability >= 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "prediction": int(prediction),
        "failure_probability": float(probability),
        "risk_level": risk
    }


if __name__ == "__main__":

    result = predict_machine_failure(
        machine_type="M",
        air_temperature=300.0,
        process_temperature=310.0,
        rotational_speed=1500,
        torque=40.0,
        tool_wear=100
    )

    print("\nMACHINE FAILURE PREDICTION")
    print("-------------------------")
    print("Prediction:", result["prediction"])
    print(
        "Failure probability:",
        f"{result['failure_probability']:.2%}"
    )
    print("Risk level:", result["risk_level"])
