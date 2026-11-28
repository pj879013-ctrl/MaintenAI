
import streamlit as st

from src.explainability import (
    explain_prediction,
    create_explanation_chart
)


sample_data = {
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100
}

importance = explain_prediction(sample_data)

print("\nSHAP FEATURE IMPORTANCE")
print(importance.to_string(index=False))

fig = create_explanation_chart(importance)

st.title("MaintenAI – Explainable AI")
st.pyplot(fig)
