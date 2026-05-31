# 💳 Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using four classification algorithms on a dataset of ~550,000 real-world transactions. The project covers end-to-end ML pipeline development — from feature engineering to model evaluation — with a strong focus on handling severe class imbalance.

---

## 📌 Problem Statement

Credit card fraud is a critical problem in financial services, with fraudulent transactions accounting for a tiny fraction of overall activity. This severe class imbalance (legitimate:fraud ≈ 259:1) makes detection challenging — models that simply predict "not fraud" achieve high accuracy but are operationally useless. This project addresses that challenge by building and comparing four models optimized for fraud recall.

---

## 📁 Dataset

- **Source:** Transaction Details 2020 (simulated real-world transactions)
- **Size:** ~550,000 transactions
- **Class Distribution:** ~166,076 legitimate : ~640 fraudulent (259:1 imbalance)
- **Target Variable:** `is_fraud` (binary: 0 = legitimate, 1 = fraudulent)

### Raw Features Used
| Feature | Description |
|---|---|
| `amt` | Transaction amount |
| `category` | Merchant category |
| `city`, `state` | Cardholder location |
| `job` | Cardholder occupation |
| `gender` | Cardholder gender |
| `lat`, `long` | Cardholder coordinates |
| `merch_lat`, `merch_long` | Merchant coordinates |
| `dob` | Date of birth |
| `trans_date_trans_time` | Transaction timestamp |
| `city_pop` | Population of cardholder's city |

---

## ⚙️ Feature Engineering

Three key features were engineered from raw data:

| Engineered Feature | Method | Rationale |
|---|---|---|
| `hour` | Extracted from transaction timestamp | Fraud is more frequent at night |
| `age` | Calculated from DOB and transaction date | Age correlates with fraud risk profile |
| `distance_km` | **Haversine formula** between cardholder and merchant coordinates | Large distances may indicate card-not-present fraud |

Additional preprocessing:
- Dropped irrelevant identifiers: `cc_num`, `merchant`, `first`, `last`, `zip`, `street`, `trans_num`, `unix_time`
- Filtered dataset to cardholders aged **18 and above**
- Applied **Label Encoding** to categorical features: `category`, `city`, `state`, `job`, `gender`
- Applied **StandardScaler** to numerical features for Logistic Regression
- **70/30 stratified train-test split** to preserve class distribution

---

## 🤖 Models Trained

All models were configured to handle class imbalance without synthetic oversampling (SMOTE avoided to prevent data leakage):

| Model | Imbalance Handling | Key Hyperparameters |
|---|---|---|
| **Random Forest** | `class_weight='balanced'` | `n_estimators=100`, `max_depth=8`, `min_samples_leaf=50` |
| **Decision Tree** | `class_weight='balanced'` | `max_depth=8`, `min_samples_leaf=10` |
| **Logistic Regression** | `class_weight='balanced'` | `max_iter=1000`, custom threshold = 0.9 |
| **XGBoost** | `scale_pos_weight=259.5` | `n_estimators=100`, `max_depth=6`, `eval_metric='auc'` |

---

## 📊 Model Comparison

| Model | ROC-AUC | Notes |
|---|---|---|
| **XGBoost** | **0.9957** ✅ | Best overall; highest discrimination power |
| Random Forest | ~0.97 | Strong performance, slight overfitting tendency |
| Decision Tree | ~0.93 | Simpler, less stable |
| Logistic Regression | ~0.90 | Baseline; interpretable via odds ratios |

> **XGBoost** with `scale_pos_weight` achieved the highest ROC-AUC of **0.9957**, making it the recommended model for deployment.

---

## 🗂️ Repository Structure

```
credit-card-fraud-detection/
│
├── Credit_Card_Fraud_Analysis.ipynb         # Main analysis notebook
├── README.md				      # Project documentation
├── Credit_Card_Fraud_Analysis_Report.docx   # Full analysis report
└── requirements.txt                         # Python dependencies
```

---

## 🔧 Setup & Usage

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

### Run the Notebook
```bash
jupyter notebook Credit_Card_Fraud_Analysis.ipynb
```

> **Note:** Update the dataset path in cell 1 to your local file location before running.

---

## 🔍 Key Findings

- **Transaction amount (`amt`)** and **distance between cardholder and merchant (`distance_km`)** are the strongest predictors of fraud
- Fraudulent transactions tend to cluster in **late-night hours** and involve **unusually high transaction amounts**
- XGBoost with `scale_pos_weight` outperforms all other models, leveraging boosting to correct for class imbalance at the algorithmic level
- Logistic Regression, while least accurate, provides interpretable **odds ratios** per feature — useful for regulatory compliance contexts

---

## 🧰 Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-lightblue)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-purple)

---

> ⚠️ **Note:** The dataset (`fraudTest.csv`, ~212MB zip) is not included in this
> repository due to GitHub's file size limit. Download it from
> [Kaggle — Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection?resource=download).
> Only `fraudTest.csv` was used for this analysis.

---

## 👩‍💻 Author

**Soumi Maiti** | MBA Candidate (Business Analytics & Systems Management) | IISWBM, Kolkata  
[LinkedIn](www.linkedin.com/in/soumi-maiti-2k26)

---

## 📄 License

This project is part of an MBA dissertation. Dataset is for academic use only.
