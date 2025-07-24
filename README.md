# 💓 Heart Disease Risk Prediction with MLflow, Streamlit Cloud & CI/CD

An end-to-end machine learning project to predict the likelihood of heart disease using patient health metrics. The pipeline includes data preprocessing, model training with MLflow tracking, and a deployed Streamlit app with CI/CD integration via GitHub Actions.

---

## 🚀 Live Demo

🌐 [View App on Streamlit Cloud](https://nj7fxaqqstfvuqneujzkhq.streamlit.app/)

---

## 📌 Project Overview

This project uses a classification approach to predict **"Low Risk"** or **"High Risk"** of heart disease based on features like age, blood pressure, cholesterol, etc.

---

## 🎯 Objectives

- Build a modular ML pipeline
- Track experiments using MLflow
- Handle imbalanced datasets
- Serve predictions via a Streamlit web app
- Automate deployments with GitHub Actions + Streamlit Cloud

---

## 🛠️ Tech Stack

| Component        | Tools Used                                  |
|------------------|---------------------------------------------|
| Language         | Python                                      |
| ML Libraries     | scikit-learn, XGBoost, imbalanced-learn     |
| Experimentation  | MLflow                                      |
| Deployment       | Streamlit Cloud                             |
| CI/CD            | GitHub Actions                              |
| Data Handling    | pandas, NumPy                               |
| Visualization    | matplotlib, seaborn                         |

---


---

## 🔁 Workflow Summary

1. Load & preprocess data
2. Balance classes using SMOTE
3. Train multiple models (Decision Tree, Random Forest, XGBoost)
4. Log metrics and artifacts with MLflow
5. Select best model based on ROC-AUC
6. Deploy `app.py` on Streamlit Cloud
7. Auto-deploy with every GitHub push using GitHub Actions

---

## 🔍 Sample Prediction Output

Streamlit UI allows users to:

- Input values like Age, BP, Cholesterol, etc.
- Select dropdown values for Categorical features
- Click **Predict**
- View result:
  - ✅ **"Low Risk"**
  - ⚠️ **"High Risk"**

---

## 📈 Model Performance (Sample)

| Model          | Accuracy | Precision | Recall | ROC-AUC |
|----------------|----------|-----------|--------|---------|
| Decision Tree  | 0.85     | 0.81      | 0.79   | 0.88    |
| Random Forest  | 0.91     | 0.89      | 0.87   | 0.94    |
| XGBoost        | 0.93     | 0.91      | 0.90   | 0.96    |

🔖 Logged to MLflow Registry

---

## ✅ Key Highlights

- ✔️ End-to-end modular ML pipeline
- 🌲 Feature importance with Random Forest
- ⚖️ Class imbalance handled via **SMOTE**
- 📊 MLflow used for tracking metrics & artifacts
- 🖥️ Streamlit app for real-time predictions
- 🔁 CI/CD with GitHub Actions + Streamlit Cloud

---

## 🛡️ CI/CD with GitHub Actions

A workflow file `ci.yml` runs checks to:
- ✅ Install dependencies
- ✅ Run `app.py` to confirm app boots
- ✅ Optionally run tests (can be added)
- ✅ Auto-deploy to Streamlit Cloud (on push to `main`)

---

## 📦 How to Run Locally

```bash
# 1. Clone repo
git clone https://github.com/jeevitharamsudha16/Heart-Disease-Prediction-with-MLflow-CI-CD-and-Streamlit-Cloud-Deployment.git
cd Heart-Disease-Prediction...

# 2. Create virtual environment
python -m venv env
source env/bin/activate   # Windows: env\Scripts\activate

# 3. Install packages
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py

## 📝 Future Improvements

- 🔍 **Add Drift Detection with Evidently AI**  

- 🐳 **Add Docker Support**  

- 🔁 **Add Retraining Module**  

- ☁️ **Integrate Cloud Model Registry**  

- 💡 **Add Model Explainability (SHAP, LIME)**  


