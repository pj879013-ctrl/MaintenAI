import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from src.explainability import create_explanation_chart, explain_prediction
from src.history import load_history, save_prediction
from src.prediction import predict_machine_failure
from src.report_generator import generate_maintenance_report


# PAGE CONFIGURATION
st.set_page_config(
    page_title="MaintenAI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)


# SESSION STATE
if "latest_sensor_data" not in st.session_state:
    st.session_state.latest_sensor_data = None
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_importance" not in st.session_state:
    st.session_state.latest_importance = None
if "latest_report_bytes" not in st.session_state:
    st.session_state.latest_report_bytes = None


# PROFESSIONAL DARK THEME
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }
    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1 {
        color: #60a5fa !important;
        font-weight: 800 !important;
    }
    h2, h3 {
        color: #e2e8f0 !important;
    }
    p, label {
        color: #cbd5e1;
    }
    div[data-testid="stMetric"] {
        background: #172238;
        border: 1px solid #263b5c;
        padding: 18px;
        border-radius: 14px;
    }
    div[data-testid="stMetricValue"] {
        color: #60a5fa;
        font-weight: 700;
    }
    .stButton > button {
        background: #2563eb;
        color: white;
        border: 0;
        border-radius: 9px;
        padding: 0.55rem 1rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        background: #1d4ed8;
        color: white;
        border: 0;
    }
    section[data-testid="stSidebar"] {
        background: #111c31;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #263b5c;
        border-radius: 10px;
    }
    hr {
        border-color: #263b5c;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# HEADER
st.title("⚙️ MaintenAI")
st.subheader("Predictive Maintenance Intelligence Platform")
st.write(
    "Estimate machine failure risk from industrial sensor readings "
    "using machine learning and explainable AI."
)
st.divider()


# SIDEBAR NAVIGATION
# Define `page` before using it in any page condition.
st.sidebar.title("MaintenAI")
st.sidebar.caption("Predictive Maintenance Intelligence")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Machine Prediction",
        "Prediction History",
        "Model Performance",
        "About",
    ],
)


# DASHBOARD
if page == "Dashboard":
    st.title("Control Center")
    st.write(
        "Industrial machine monitoring and predictive failure intelligence."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Records", "10,000")
    col2.metric("Test Accuracy", "96.65%")
    col3.metric("Failure Recall", "80.88%")
    col4.metric("Failure Records", "339")
    st.caption(
        "Metrics shown are from the current AI4I 2020 dataset experiment."
    )
    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Machine Failure Distribution")
        failure_data = pd.DataFrame(
            {
                "Machine Status": ["Normal", "Failure"],
                "Count": [9661, 339],
            }
        )
        pie_fig = px.pie(
            failure_data,
            names="Machine Status",
            values="Count",
            hole=0.58,
            title="Failure vs Normal Machines",
        )
        pie_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0b1120",
            font_color="#e5e7eb",
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with right:
        st.subheader("Model Comparison")
        comparison_path = "reports/model_comparison.csv"
        if os.path.exists(comparison_path):
            results = pd.read_csv(comparison_path)
            if {"Model", "F1 Score"}.issubset(results.columns):
                bar_fig = px.bar(
                    results,
                    x="Model",
                    y="F1 Score",
                    color="Model",
                    title="F1 Score by Model",
                    range_y=[0, 1],
                )
                bar_fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#0b1120",
                    font_color="#e5e7eb",
                )
                st.plotly_chart(bar_fig, use_container_width=True)
            else:
                st.warning(
                    "The model comparison file does not contain the "
                    "expected Model and F1 Score columns."
                )
        else:
            st.info("Model comparison will appear after model training.")

    st.divider()
    st.subheader("Platform Capabilities")
    cap1, cap2, cap3 = st.columns(3)
    with cap1:
        st.info(
            "**Predictive AI**\n\n"
            "Estimates machine failure probability from sensor readings."
        )
    with cap2:
        st.info(
            "**Explainable AI**\n\n"
            "Uses SHAP values to show how features influence a prediction."
        )
    with cap3:
        st.info(
            "**Maintenance Reports**\n\n"
            "Creates downloadable PDF summaries of predictions."
        )
    st.caption("Dataset: AI4I 2020 Predictive Maintenance Dataset.")


# MACHINE PREDICTION
elif page == "Machine Prediction":
    st.header("Machine Failure Prediction")
    st.write("Enter the machine sensor readings below.")

    input_col1, input_col2 = st.columns(2)
    with input_col1:
        machine_type = st.selectbox("Machine Type", ["L", "M", "H"], index=1)
        air_temperature = st.number_input(
            "Air Temperature (K)",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1,
        )
        process_temperature = st.number_input(
            "Process Temperature (K)",
            min_value=300.0,
            max_value=320.0,
            value=310.0,
            step=0.1,
        )
    with input_col2:
        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500,
            step=10,
        )
        torque = st.number_input(
            "Torque (Nm)",
            min_value=3.0,
            max_value=80.0,
            value=40.0,
            step=0.5,
        )
        tool_wear = st.number_input(
            "Tool Wear (minutes)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
        )

    if st.button("Predict Machine Failure", type="primary"):
        # Keep the exact feature names used by the trained model.
        sensor_data = {
            "Type": machine_type,
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }

        try:
            with st.spinner(
                "Analyzing sensor readings and generating explanation..."
            ):
                prediction_result = predict_machine_failure(
                    machine_type,
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear,
                )
                shap_importance = explain_prediction(sensor_data)

                # Save history once, only for a new prediction.
                save_prediction(sensor_data, prediction_result)

                # Keep values available across Streamlit reruns.
                st.session_state.latest_sensor_data = sensor_data
                st.session_state.latest_result = prediction_result
                st.session_state.latest_importance = shap_importance
                st.session_state.latest_report_bytes = None

            st.success("Prediction generated successfully.")
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")

    # Re-display the last prediction when Streamlit reruns,
    # such as when the report-generation button is clicked.
    if st.session_state.latest_result is not None:
        result = st.session_state.latest_result
        importance = st.session_state.latest_importance

        st.divider()
        st.subheader("Prediction Results")
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric(
            "Failure Probability",
            f"{result['failure_probability']:.2%}",
        )
        metric2.metric("Risk Level", result["risk_level"])
        metric3.metric(
            "Prediction",
            "Failure" if result["prediction"] == 1 else "No Failure",
        )

        probability = float(result["failure_probability"])
        st.progress(min(max(probability, 0.0), 1.0))

        if result["risk_level"] == "High":
            st.error(
                "High predicted risk for this input. "
                "Arrange an appropriate inspection."
            )
        elif result["risk_level"] == "Medium":
            st.warning(
                "Moderate predicted risk for this input. "
                "Review the machine condition."
            )
        else:
            st.success("Low predicted risk for this input.")

        st.caption(
            "Educational model output only; this is not a certified "
            "industrial safety assessment."
        )

        st.divider()
        st.subheader("Why did the AI make this prediction?")
        if importance is not None:
            shap_fig = create_explanation_chart(importance)
            st.pyplot(shap_fig, clear_figure=True)
            st.subheader("Sensor Contribution Details")
            st.dataframe(
                importance,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No explanation is available for this prediction.")

        st.divider()
        st.subheader("Download Maintenance Report")
        if st.button("Generate PDF Report"):
            try:
                pdf_path = generate_maintenance_report(
                    sensor_data=st.session_state.latest_sensor_data,
                    prediction_result=st.session_state.latest_result,
                    importance_df=st.session_state.latest_importance,
                )
                with open(pdf_path, "rb") as pdf_file:
                    st.session_state.latest_report_bytes = pdf_file.read()
                st.success(
                    "PDF report generated. Use the button below to download it."
                )
            except Exception as error:
                st.error(f"PDF generation failed: {error}")

        if st.session_state.latest_report_bytes is not None:
            st.download_button(
                label="Download PDF Report",
                data=st.session_state.latest_report_bytes,
                file_name="MaintenAI_Maintenance_Report.pdf",
                mime="application/pdf",
            )
    else:
        st.info(
            "Enter machine readings and click Predict Machine Failure "
            "to generate prediction results."
        )


# PREDICTION HISTORY
elif page == "Prediction History":
    st.header("Prediction History")
    try:
        history = load_history()
        if history is not None and not history.empty:
            st.metric("Total Predictions", len(history))
            st.dataframe(
                history,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download Prediction History",
                data=history.to_csv(index=False),
                file_name="maintenai_prediction_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No prediction history available yet.")
    except Exception as error:
        st.error(f"Could not load prediction history: {error}")


# MODEL PERFORMANCE
elif page == "Model Performance":
    st.header("Machine Learning Performance")
    comparison_path = "reports/model_comparison.csv"
    test_results_path = "reports/test_results.json"

    if os.path.exists(comparison_path):
        results = pd.read_csv(comparison_path)
        st.subheader("Model Comparison")
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
        )
        if {"Model", "F1 Score"}.issubset(results.columns):
            comparison_fig = px.bar(
                results,
                x="Model",
                y="F1 Score",
                color="Model",
                title="Model F1 Score Comparison",
                range_y=[0, 1],
            )
            comparison_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e5e7eb",
            )
            st.plotly_chart(comparison_fig, use_container_width=True)
    else:
        st.warning(
            "Model comparison file not found. Run model training first."
        )

    if os.path.exists(test_results_path):
        with open(test_results_path, "r", encoding="utf-8") as file:
            test_results = json.load(file)

        st.subheader("Final Test Results")
        result_col1, result_col2, result_col3 = st.columns(3)
        if "Accuracy" in test_results:
            result_col1.metric(
                "Accuracy",
                f"{test_results['Accuracy']:.2%}",
            )
        if "Recall" in test_results:
            result_col2.metric(
                "Recall",
                f"{test_results['Recall']:.2%}",
            )
        if "F1 Score" in test_results:
            result_col3.metric(
                "F1 Score",
                f"{test_results['F1 Score']:.2%}",
            )
    else:
        st.info(
            "Test results file not found. Run model evaluation first."
        )


# ABOUT
elif page == "About":
    st.header("About MaintenAI")
    st.write(
        """
        MaintenAI is an AI-powered predictive maintenance demonstration
        platform. It estimates machine failure probability using industrial
        sensor readings and a trained machine-learning model.

        **Technologies used**
        - Python
        - Pandas and NumPy
        - Scikit-learn
        - XGBoost
        - SHAP Explainable AI
        - Streamlit
        - Plotly
        - ReportLab

        **Dataset:** AI4I 2020 Predictive Maintenance Dataset.
        """
    )
    st.info(
        "MaintenAI is an educational portfolio project, not a certified "
        "industrial monitoring or safety system."
    )


# FOOTER
st.divider()
st.caption(
    "MaintenAI | Predictive Maintenance Intelligence Platform"
)
