💼 IntelliChurn — Intelligent Customer Churn Prediction & Retention System

IntelliChurn is a complete end-to-end machine learning solution designed to help telecom companies accurately identify customers who are likely to churn and provide clear retention strategies based on actual model insights.

Built with Python, scikit-learn, imbalanced-learn, SHAP, and Streamlit, IntelliChurn demonstrates strong practical ML engineering skills: data preprocessing, feature engineering, model building, handling imbalanced data, evaluating business cost, creating explainable AI outputs, and providing a fully interactive user interface.

This project is structured and documented as a professional portfolio project, showing your ability to build deployable, real-world machine learning systems.


🌟Project Overview

Customer churn is one of the biggest challenges in subscription-based industries like telecom.
Losing customers increases revenue loss, customer acquisition cost, and brand damage.

IntelliChurn solves this challenge by:

* Predicting the likelihood of customer churn
* Explaining why the customer might churn
* Suggesting targeted retention steps
* Providing an easy-to-use interactive interface
* Helping businesses reduce churn and improve customer lifetime value

This project merges analytical ML techniques with practical retention strategies.


🧠 Core Capabilities

✔ **Advanced ML Pipeline

A complete machine learning workflow including:

* Data cleaning and preprocessing
* Label encoding for categorical features
* Handling missing values
* Splitting into train/test sets
* SMOTE oversampling to fix class imbalance
* RandomForest model with class balancing
* Cross-validation for robust performance
* Threshold tuning based on business cost

✔ Explainable AI (SHAP)

IntelliChurn doesn’t just predict — it explains.

Using SHAP values, the system shows:

* Which features most influence churn
* Why a specific customer receives a high-risk score
* How different features push the prediction up or down

This makes the model transparent and business-friendly.

✔Retention Strategy Engine

Based on model insights and feature importance, IntelliChurn recommends practical business actions, such as:

* Discount-based win-back offers
* Long-term contract conversions
* Improved technical support
* Service upgrade or bundling suggestions


🖥️ **Interactive Streamlit Web Application

The system includes a clean and intuitive Streamlit UI:

* Upload a CSV file with customer data
* Get churn probability for every customer
* See predicted labels (0 = stays, 1 = churns)
* Receive recommended retention actions
* View explanations (SHAP visualizations)

This makes IntelliChurn usable for product managers, retention teams, and non-technical stakeholders.

📊Model Performance Highlights

* Uses **RandomForestClassifier** with class balancing
* SMOTE improves recall of churners significantly
* Achieves strong ROC-AUC scores
* Threshold tuned using a **cost-based decision model**
* Saves final model and threshold as production artifacts

Artifacts stored in:


models/final_model.pkl
models/threshold.json


These ensure consistent, reproducible predictions across applications.

🔍Explainability & Insights

IntelliChurn exposes:

🔸 Global important features

Such as:

* Contract type
* Monthly charges
* Tech support availability
* Tenure
* Internet service type

🔸 Local explanation

For each customer, you can visualize:

* Why the model thinks they might churn
* Which features increase/decrease risk
* How much each feature contributes



📂Project Structure


IntelliChurn/
│
├─ data/
│   ├─ churn_data.csv
│   └─ processed_churn.csv
│
├─ models/
│   ├─ final_model.pkl
│   └─ threshold.json
│
├─ notebooks/
│   └─ EDA.ipynb
│
├─ sample_data/
│   └─ sample_customers_100.csv
│
├─ src/
│   ├─ preprocess.py
│   ├─ train.py
│   ├─ predict.py
│   └─ streamlit_app.py
│
├─ assets/
│   └─ logo.png
│
├─ requirements.txt
├─ README.md
└─ .gitignore



🛠️Tech Stack & Tools

| Category        | Tools Used                 |
| --------------- | -------------------------- |
| Programming     | Python                     |
| Data Processing | Pandas, NumPy              |
| Model Training  | Scikit-learn               |
| Class Imbalance | SMOTE (imbalanced-learn)   |
| Explainability  | SHAP                       |
| Visualization   | Matplotlib, Seaborn        |
| Deployment UI   | Streamlit                  |
| Model Storage   | joblib                     |
| Documentation   | Markdown, Jupyter Notebook |



🧪How It Works (Simplified Flow)


   Raw Data
      ↓
Preprocessing (cleaning, encoding)
      ↓
Train/Test Split
      ↓
Address Imbalance (SMOTE)
      ↓
RandomForest Training + Tuning
      ↓
Evaluate + Cost-based Threshold
      ↓
Explain (SHAP)
      ↓
Save Model + Threshold
      ↓
Streamlit App for Predictions



 📁 Sample Input File

The system accepts CSV with columns like:


gender,SeniorCitizen,Partner,Dependents,tenure,
PhoneService,MultipleLines,InternetService,OnlineSecurity,
OnlineBackup,DeviceProtection,TechSupport,StreamingTV,
StreamingMovies,Contract,PaperlessBilling,PaymentMethod,
MonthlyCharges,TotalCharges


You can upload the provided:

sample_data/sample_customers_100.csv


🎯 Why IntelliChurn is a Strong Portfolio Project

* Shows complete ML engineering workflow
* Includes explainability (SHAP) — highly valued in real-world ML
* Demonstrates awareness of business cost & thresholds
* Contains a UI app for non-technical users
* Ready for deployment
* Clean folder structure like real projects
* Easy for interviewers to understand

This makes IntelliChurn a standout ML project for hiring managers and recruiters.

📬Contact

Feel free to add:

* Geeturi Navneeth
* https://www.linkedin.com/in/g3navneeth/
* profgnav@gmail.com

