# MaintenAI – AI-Powered Predictive Maintenance Platform

## 🚀 Live Demo

**Try MaintenAI here:**

[🌐 Launch MaintenAI Application](https://maintenai-u2dygtsnjkvtlhjeokqqhm.streamlit.app/)

Experience AI-powered machine failure prediction, interactive dashboards, SHAP explainability, and downloadable maintenance reports.

## Project Overview

MaintenAI is a machine learning-based predictive maintenance platform designed to predict potential machine failures using industrial sensor data.

The application uses machine learning algorithms, including XGBoost, to analyze machine operating conditions and estimate the probability of failure.

It provides an interactive dashboard, machine failure predictions, model performance analysis, SHAP-based explainability, prediction history, and downloadable maintenance reports.

## Features

- **Interactive Dashboard:** View machine failure statistics and key performance indicators.
- **Machine Failure Prediction:** Predict potential machine failures using sensor readings.
- **Machine Learning Models:** Compare Logistic Regression, Random Forest, and XGBoost.
- **Model Explainability:** Understand feature contributions using SHAP.
- **Prediction History:** Store and review previous predictions.
- **PDF Reports:** Generate and download maintenance reports.
- **Model Evaluation:** View accuracy, precision, recall, F1-score, and PR AUC.

## Technologies Used

- Python 3.11
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Plotly
- Matplotlib
- Seaborn
- ReportLab
- Joblib

## Dataset

This project uses the AI4I 2020 Predictive Maintenance Dataset.

The dataset contains 10,000 records and includes machine operating measurements such as:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine failure

The dataset is used for training and evaluating machine learning models.

## Model Performance

The selected XGBoost model achieved the following results on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 96.65% |
| Precision | 50.46% |
| Recall | 80.88% |
| F1-Score | 62.15% |
| PR AUC | 78.79% |

Note: The dataset is imbalanced, so accuracy alone does not describe model performance. Precision and recall are also important when evaluating failure predictions.

## Project Structure

```text
MaintenAI/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── test_explainability.py
│
├── data/
│   └── ai4i2020.csv
│
├── models/
│   └── best_model.pkl
│
├── reports/
│   ├── best_model.json
│   ├── confusion_matrix.csv
│   ├── model_comparison.csv
│   └── test_results.json
│
└── src/
    ├── evaluation.py
    ├── explainability.py
    ├── history.py
    ├── prediction.py
    ├── preprocessing.py
    ├── report_generator.py
    └── visualization.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pj879013-ctrl/MaintenAI.git
```

### 2. Open the project folder

```bash
cd MaintenAI
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Training

To train the machine learning models again, run:

```bash
python train_model.py
```

## Future Improvements

- Real-time industrial sensor integration.
- IoT-based machine monitoring.
- Advanced failure prediction models.
- Automated maintenance alerts.
- Cloud-based predictive maintenance services.

## Project Limitations

MaintenAI is an educational machine learning project built using a public dataset. Its predictions are estimates and should not be used as the sole basis for real industrial maintenance or safety decisions.

## Author

**MaintenAI – Predictive Maintenance Using Machine Learning**

GitHub: https://github.com/pj879013-ctrl/MaintenAI

## License

This project is available for educational and learning purposes.
