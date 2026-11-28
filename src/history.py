
import os
import pandas as pd
from datetime import datetime

HISTORY_PATH = "reports/prediction_history.csv"


def save_prediction(sensor_data, result):

    os.makedirs("reports", exist_ok=True)

    record = {
        "Timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        **sensor_data,
        "Failure Probability": result["failure_probability"],
        "Risk Level": result["risk_level"],
        "Prediction": result["prediction"]
    }

    new_record = pd.DataFrame([record])

    if os.path.exists(HISTORY_PATH):
        new_record.to_csv(
            HISTORY_PATH,
            mode="a",
            header=False,
            index=False
        )
    else:
        new_record.to_csv(
            HISTORY_PATH,
            index=False
        )


def load_history():

    if os.path.exists(HISTORY_PATH):
        return pd.read_csv(HISTORY_PATH)

    return pd.DataFrame()
