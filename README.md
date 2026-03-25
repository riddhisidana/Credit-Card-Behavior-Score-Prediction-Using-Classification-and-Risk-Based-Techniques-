# 💳 Credit Card Default Prediction — Behaviour Score Model

> **Finance Club IIT Roorkee · Open Project Summer 2025**  
> Riddhi Sidana (23322023)

A production-style credit risk classification system that predicts next-month credit card defaults — built with domain-driven feature engineering, business-aligned evaluation, and full model explainability via SHAP + LIME.

---

## 🎯 Business Problem

Bank A needs a **forward-looking Behaviour Score** to proactively manage credit exposure before defaults occur. This model flags high-risk customers in advance, enabling early interventions like payment reminders, credit freezes, or collateral demands — directly reducing NPAs.

> *Missing a defaulter is far costlier than a false alarm. The entire pipeline is designed around that asymmetry.*

---

## 📦 Dataset

| Property | Details |
|---|---|
| **Train Size** | 25,247 customers · 27 features |
| **Validation Set** | ~5,000 unlabeled records |
| **Target** | `next_month_default` (Binary: 1 = Default) |
| **Class Balance** | ~19% Default · ~81% No Default |
| **Missing Values** | `age` column only → handled via grouped median imputation |

**Feature Categories:** Credit limit, 6-month repayment status (`pay_0`–`pay_6`), 6-month bill amounts, 6-month payment amounts, demographics (age, sex, education, marriage)

---

## ⚙️ Pipeline Overview

```
Raw Data → Grouped Median Imputation → Feature Engineering
         → EDA & Financial Analysis → SMOTE (Imbalance Handling)
         → Model Training (4 Models) → Threshold Tuning (F2-optimized)
         → SHAP + LIME Explainability → Validation Predictions
```

---

## 🔧 Feature Engineering

Custom financially-meaningful features engineered from raw behavioral data:

| Feature | Description | Business Logic |
|---|---|---|
| `pay_mean` | Avg repayment status over 6 months | Higher → chronic delinquency |
| `pay_to_bill_ratio` | Total payment ÷ total bill | < 0.9 = underpayer, high default risk |
| `utilization` | Avg bill ÷ credit limit | > 35% → financially stressed |
| `payer_type` | Underpayer / Balanced / Overpayer | Behavioral segmentation |
| `full_repayment_flag` | Consistently pays in full | Strong negative default signal |

**Key EDA Findings:**
- Customers with `pay_to_bill_ratio < 0.1` have ~24% default rate
- Low credit limit (<₹100k) → 31.9% default rate vs 9.2% for limits >₹500k
- `pay_0 ≥ 1` (recent delinquency) is the single strongest default signal
- 30% utilization + 6 missed payments → ~73% default probability

---

## 🤖 Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | **F2 Score** | ROC-AUC |
|---|---|---|---|---|---|---|
| **LightGBM** ✅ | 0.778 | 0.438 | **0.614** | 0.512 | **0.5685** | **0.779** |
| XGBoost | 0.785 | 0.447 | 0.530 | 0.485 | 0.511 | 0.749 |
| Logistic Regression | 0.773 | 0.431 | 0.597 | 0.500 | 0.554 | 0.764 |
| Decision Tree | 0.750 | 0.357 | 0.392 | 0.373 | 0.384 | 0.613 |

> **Why F2 over F1?** In credit risk, a missed defaulter (false negative) causes direct financial loss. F2 penalizes false negatives twice as heavily as false positives — perfectly aligned with the bank's risk appetite.

---

## 🎚️ Threshold Tuning

Standard classifiers default to a 0.5 cutoff — suboptimal for imbalanced, cost-asymmetric problems.

- Swept `predict_proba()` thresholds from 0.0 → 1.0 in 0.01 steps
- Selected threshold that **maximizes F2 score**
- **Optimal threshold: 0.37** (vs default 0.50)
- Result: Recall improved to **75%** while maintaining reasonable precision

---

## 🔍 Model Explainability

**SHAP (Global):** Top default drivers across all customers
```
avg_delay > pay_0 > utilization_ratio > Bill_amt1 > pay_mean > LIMIT_BAL
```

**LIME (Local):** Per-customer explanations for individual predictions — critical for regulatory compliance and loan officer transparency.

Both tools ensure the model satisfies audit requirements (RBI/FED frameworks) and builds stakeholder trust in AI-driven lending decisions.

---

## 📊 Risk Segmentation Framework

| Customer Profile | Risk Level | Recommended Action |
|---|---|---|
| High delinquency + any utilization | 🔴 Very High | Trigger early warning system |
| Moderate delinquency + high utilization | 🟠 High | Reduce credit exposure |
| Low delinquency + high utilization | 🟡 Monitor | Possibly credit-hungry but disciplined |
| Low utilization + low delinquency | 🟢 Low | Good customer — retention focus |

---

## 📈 Final Model Performance (After SMOTE + Threshold Tuning)

```
Accuracy  : ~0.66       Recall    : ~0.75
Precision : ~0.33       F2 Score  : 0.6002
ROC-AUC   : ~0.779      Threshold : 0.37
```

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-Best%20Model-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-Compared-orange)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![LIME](https://img.shields.io/badge/LIME-Local%20Explainability-blueviolet)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-orange?logo=scikit-learn)

---

## 📁 Repository Structure

```
credit-default-prediction/
├── data/
│   ├── train.csv
│   └── validation.csv
├── notebooks/
│   └── credit_default_analysis.ipynb
├── submissions/
│   └── submission_23322023.csv
├── reports/
│   └── Finclub_Summer_Project_2025_report_23322023.pdf
└── README.md
```

---

## 💡 Key Takeaways

- **Delinquency history outweighs low utilization** — a customer with low credit usage but 6 missed payments is far riskier than a high-utilizer who pays on time
- **Threshold tuning is not optional** in class-imbalanced, cost-asymmetric problems — it's a core modeling decision
- **SMOTE alone is insufficient** — pairing it with threshold tuning and F2 optimization yields materially better recall
- **Engineered features drove performance** — `pay_to_bill_ratio`, `utilization`, and `payer_type` were more predictive than most raw features
- **Explainability is a business requirement**, not a bonus — SHAP + LIME are necessary for regulatory trust in fintech deployments

---
