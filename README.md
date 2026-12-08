# Industrial IoT Predictive Maintenance Dashboard

An end-to-end machine learning project for predicting machine failures using industrial IoT sensor data. The project compares unsupervised anomaly detection techniques with supervised learning models and deploys the best-performing model in an interactive Streamlit dashboard.

---

## Project Overview

Modern manufacturing systems generate continuous streams of sensor data, including temperature, rotational speed, torque, and tool wear. Detecting potential failures before they occur enables predictive maintenance, reducing downtime and maintenance costs.

This project uses the AI4I 2020 Predictive Maintenance dataset to:

- Perform exploratory data analysis (EDA)
- Preprocess and encode categorical features
- Train multiple machine learning models
- Compare supervised and unsupervised approaches
- Select the best-performing model
- Deploy an interactive Streamlit application

---

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

[UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset?utm_source=chatgpt.com)

### Features Used

- Machine Type (`L`, `M`, `H`)
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
- Engineered: Power [W] (torque × speed), Temp diff [K] (process − air), Strain (torque × tool wear)

### Target Variable

- `Machine failure`
  - `0` → Normal operation
  - `1` → Failure

---

## Project Workflow

1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis
3. One-Hot Encoding of Machine Type
4. Model Training
5. Model Evaluation
6. Model Comparison
7. Feature Importance Analysis
8. Model Serialization with Joblib
9. Streamlit Dashboard Development
10. Deployment

---

## Models Implemented

### Unsupervised Models

- Isolation Forest
- One-Class SVM

### Supervised Models

- Random Forest Classifier

---

## Model Performance Summary

| Model | Type | Precision (Failure) | Recall (Failure) | F1-Score |
|------|------|-------------------:|----------------:|---------:|
| Isolation Forest | Unsupervised | 0.15 | 0.15 | 0.15 |
| One-Class SVM | Unsupervised | 0.06 | 0.94 | 0.12 |
| HistGradientBoosting | Supervised | 0.92 | 0.82 | 0.87 |
| Random Forest (threshold 0.35) | Supervised | 0.95 | 0.82 | 0.88 |

### Final Model Selection

The Random Forest classifier was selected as the final model because it provided the best balance between precision and recall and achieved the highest F1-score for machine failure detection. It uses a stratified 80/20 split, balanced class weights, and a 0.35 decision threshold chosen by 5-fold cross-validation on the training set.

---

## Key Findings

- Supervised learning significantly outperformed unsupervised anomaly detection because labeled failure data was available.
- Torque, rotational speed, and tool wear were among the most influential predictors.
- Random Forest successfully detected 34 out of 39 failures in the test set.
- Only 5 failures were missed, making the model suitable for predictive maintenance applications.

---

## Confusion Matrix (Random Forest)

```text
[[1934   27]
 [   5   34]]
```
---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

---

## Project Structure

```text
IOT Anomaly Detection Project/
│
├── Database Source.txt
├── DB.csv
├── Processed_DB.csv
├── EDA.ipynb
├── Model_training.ipynb
├── RandomForestModel.pkl
├── IsolationForest.pkl
├── SVMData.pkl
├── feature_columns.pkl
├── app.py
├── requirements.txt
├── README.md
└── .venv/
```
## Visualizations

### Feature Importance (Random Forest)

This chart shows which sensor readings contributed most to machine failure prediction. Torque, rotational speed, and tool wear were the strongest predictors, indicating that mechanical stress and component degradation are the most influential factors.

<img width="630" height="470" alt="FeaturesVSImportance" src="https://github.com/user-attachments/assets/39cd0f93-a3eb-446f-9da9-1de0b1b95308" />

---

### Failure Distribution: Torque vs Tool Wear

This scatter plot illustrates how machine failures are distributed with respect to torque and tool wear. Failure instances are more concentrated at higher torque levels and greater tool wear, supporting the predictive maintenance hypothesis.

<img width="578" height="432" alt="MachineFailure_wrt_torque and total_wear" src="https://github.com/user-attachments/assets/4d373eee-669a-4ef8-a78d-ae387c945924" />

---

### Model Performance Comparison (F1-Score)

This chart compares the F1-scores of all implemented models. The Random Forest classifier significantly outperformed the unsupervised anomaly detection methods, demonstrating the advantage of supervised learning when labeled failure data is available.

<img width="652" height="455" alt="ModelPerformances" src="https://github.com/user-attachments/assets/edac1d52-7829-43c4-a89e-8b183c2225c3" />

