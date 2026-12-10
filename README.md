# 📉 Customer Churn Prediction & Retention Intelligence Dashboard

**Python | Machine Learning | Scikit-learn | Streamlit | Pandas | NumPy**

## 📌 Project Overview

The Customer Churn Prediction & Retention Intelligence Dashboard is a Python-based Machine Learning application designed to identify customers who may discontinue a business service.

It uses a Random Forest Classification model to analyze customer characteristics, including subscription tenure, monthly charges, contract type, internet service, and customer support interactions.

The application provides churn probability predictions, customer retention analytics, model evaluation metrics, and an interactive dashboard.

## 🎯 Objectives

- Understand customer churn patterns.
- Generate and analyze customer records.
- Train a classification model.
- Predict customer churn probability.
- Identify customers with potentially high churn risk.
- Evaluate machine learning performance.
- Support data-driven customer retention decisions.

## ⚙️ Features

- Synthetic customer dataset generation.
- Customer churn classification.
- Random Forest model training.
- Numerical feature scaling.
- Categorical feature encoding.
- Train-test splitting.
- Individual customer churn prediction.
- Churn probability calculation.
- Low, Medium, and High risk classification.
- Contract-wise churn analysis.
- Internet-service-wise churn analysis.
- Accuracy, Precision, Recall, and F1-score evaluation.
- ROC-AUC evaluation.
- Confusion matrix visualization.
- Customer prediction CSV export.

## 🧠 Workflow

1. Generate customer records using NumPy.
2. Load and validate the dataset.
3. Separate customer features and churn target.
4. Split data into training and testing sets.
5. Scale numerical features.
6. Encode categorical features using One-Hot Encoding.
7. Train the Random Forest classifier.
8. Evaluate model performance.
9. Predict churn probability for individual customers.
10. Categorize customers according to predicted risk.
11. Export customer prediction results.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Interactive dashboard |
| Pandas | Data processing |
| NumPy | Dataset generation |
| Scikit-learn | Machine Learning |
| Random Forest | Classification algorithm |
| One-Hot Encoding | Categorical feature processing |
| StandardScaler | Numerical feature scaling |
| Matplotlib | Confusion matrix visualization |

## 📊 Dataset Information

The project generates 1,200 synthetic customer records using NumPy.

| Feature | Description |
|---|---|
| tenure_months | Customer subscription duration |
| monthly_charges | Monthly service charges |
| contract | Customer contract type |
| internet_service | Type of internet service |
| support_calls | Number of customer support calls |
| payment_method | Customer payment method |
| paperless_billing | Paperless billing preference |
| churn | Customer churn status |

**Target variable:** `churn`

- 0 = Customer retained
- 1 = Customer churned

The dataset is generated using predefined probabilistic rules and is intended for demonstration and learning.

## 📈 Model Evaluation

The Random Forest classifier is evaluated using:

- Accuracy: Overall classification correctness.
- Precision: Correct churn predictions among predicted churn cases.
- Recall: Actual churn cases correctly identified.
- F1-score: Balance between precision and recall.
- ROC-AUC: Ability to distinguish between churn classes.
- Confusion Matrix: Classification result breakdown.

The dataset is divided into 80% training data and 20% testing data.

## 🔍 Customer Churn Prediction

The application accepts customer information such as:

```text
Tenure: 12 months
Monthly Charges: ₹75
Contract: Month-to-month
Internet Service: Fiber optic
Support Calls: 2
Payment Method: Electronic check
Paperless Billing: Yes
```

The trained model estimates the customer's churn probability and assigns a risk category.

### Risk Categories

| Probability | Risk Level |
|---|---|
| Below 40% | Low |
| 40% to below 70% | Medium |
| 70% or above | High |

These thresholds are demonstration rules and can be adjusted according to business requirements.

## 📁 Project Structure

```text
customer-churn-intelligence/
│
├── app.py
├── model.py
├── data_generator.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── .gitkeep
```

## 📂 Generated Files

| File | Description |
|---|---|
| customer_churn.csv | Generated synthetic customer dataset |
| customer_churn_predictions.csv | Exported customer prediction report |

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/ayushman-ece/customer-churn-intelligence.git
```

### 2. Open the project folder

```bash
cd customer-churn-intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate on Windows

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Generate the dataset

```bash
python data_generator.py
```

### 7. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your default browser.

## 🧪 Testing

1. Generate the customer dataset.
2. Launch the Streamlit application.
3. Review customer churn analytics.
4. Check classification performance.
5. Enter sample customer information.
6. Generate an individual churn prediction.
7. Review the risk category.
8. Download the customer prediction report.

## 📚 Key Concepts Learned

- Supervised Machine Learning
- Binary Classification
- Random Forest Classification
- Feature Engineering
- One-Hot Encoding
- Feature Scaling
- Scikit-learn Pipelines
- Train-test splitting
- Classification metrics
- ROC-AUC
- Confusion Matrix
- Probability-based prediction
- Synthetic dataset generation
- Interactive dashboard development

## ⚠️ Limitations

- Uses synthetic demonstration data rather than real customer records.
- Model performance does not represent real-world business performance.
- Predictions depend on predefined dataset generation rules.
- Risk thresholds are manually selected.
- Does not explain individual predictions using SHAP or other explainability techniques.
- Does not connect to live CRM or customer databases.

## 🔮 Future Improvements

- Train using real telecom customer datasets.
- Compare Random Forest with XGBoost and Logistic Regression.
- Add SHAP-based model explainability.
- Introduce customer segmentation.
- Add retention strategy recommendations.
- Implement model hyperparameter tuning.
- Add model persistence and retraining.
- Integrate CRM APIs.
- Deploy with secure user authentication.

## 👨‍💻 Author

**Ayushman Tiwari**

GitHub: [@ayushman-ece](https://github.com/ayushman-ece)

⭐ If you find this project useful, consider giving the repository a star!