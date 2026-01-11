**Problem Statement :**
The goal of this project is to predict whether a credit card transaction is fraudulent based on anonymized transaction features, in order to help financial institutions reduce monetary loss caused by fraud.

## Dataset
- Source: Credit Card Fraud Detection Dataset
- Transactions made by European cardholders
- Highly imbalanced dataset (~0.17% fraud cases)

## Target Variable
- Class (0 = Legitimate, 1 = Fraud)

## Evaluation Metrics
- Primary: Precision-Recall AUC (PR-AUC)
- Secondary: Recall, Precision

## Data Splitting Strategy
- Train: 70%
- Validation: 15%
- Test: 15%
- Stratified split used to preserve class distribution
- Test set remains untouched until final evaluation


Excellent — **Day-27 is what makes your model trustworthy**.
This is where ML becomes **explainable engineering**, not a black box.

---

# ✅ DAY-27: Model Explainability (Trust, Debugging & Validation)

*(Applied to Credit Card Fraud Detection)*

---

## 🎯 Day-27 Outcome

By the end of today, you will:

* Explain **why** the model predicts fraud
* Validate whether the model learned **real signals**
* Detect **data leakage or spurious features**
* Communicate model behavior to **non-ML stakeholders**
* Answer **senior interview questions on explainability**

📌 Senior mindset:

> “If I can’t explain a model, I don’t deploy it.”

---

## 1️⃣ Why Explainability Matters

Explainability helps with:

* **Trust** (business & regulators)
* **Debugging** model errors
* **Bias detection**
* **Model validation**

In fraud detection, this is **non-negotiable**.

---

## 2️⃣ Levels of Explainability (Interview Clarity)

| Level  | Question Answered                 |
| ------ | --------------------------------- |
| Global | Which features matter overall?    |
| Local  | Why this transaction was flagged? |

---

## 3️⃣ Global Explainability Methods

### 🔹 1. Model-Based Feature Importance

Available for:

* Tree models (Random Forest, XGBoost)

```python
model.feature_importances_
```

📌 Limitation:

* Biased toward high-cardinality features

---

### 🔹 2. Permutation Importance (Preferred)

Measures performance drop when a feature is shuffled.

```python
from sklearn.inspection import permutation_importance

r = permutation_importance(
    pipeline,
    X_val,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring="average_precision"
)
```

📌 Senior signal:

> “Permutation importance is model-agnostic and safer.”

---

## 4️⃣ Interpreting Fraud Features (Important)

For this dataset:

* Features `V1–V28` are PCA components
* Business meaning is limited
* Focus on **relative importance**, not semantics

📌 Interview line:

> “Due to PCA transformation, interpretability is relative, not semantic.”

---

## 5️⃣ Local Explainability (Why This Prediction?)

### Conceptual (No heavy SHAP needed)

Ask:

* Was probability just above threshold?
* Is prediction stable to small changes?
* Does transaction look extreme?

📌 Senior framing:

> “Local explainability is about debugging decisions.”

---

## 6️⃣ What to Look for (Sanity Checks)

✔ Are top features stable across folds?
✔ Does `Amount` behave logically?
✔ Are no leaked features dominating?

❌ If one feature dominates → investigate
❌ If performance collapses after permutation → feature dependency

---

## 7️⃣ Explainability ≠ Causality

📌 Interview killer line:

> “Feature importance explains correlation, not causation.”

Never claim:
❌ “Feature X causes fraud”

---

## 8️⃣ How to Explain This Model (Stakeholder Version)

Use this structure:

> “The model identifies patterns across multiple anonymized transaction features. We validated that predictions are driven by consistent signals rather than noise, and verified that no single feature dominates the decision.”

This sounds **very senior**.

---

## 9️⃣ Common Interview Traps

❌ Using SHAP without understanding
❌ Confusing importance with causality
❌ Ignoring stability across datasets
❌ Over-explaining PCA features

---

## 🔟 Day-27 Checklist

✔ Global feature importance computed
✔ Permutation importance evaluated
✔ Sanity checks performed
✔ Explainability limitations noted
✔ Interview explanation ready

---

## 🧠 Senior-Level Summary (Memorize)

> “I use permutation importance to validate model behavior, detect leakage, and build trust before deployment.”

---

# Day 28

# Credit Card Fraud Detection – End-to-End ML Project

## Project Overview
This project builds an end-to-end machine learning system to detect fraudulent credit card transactions.  
The dataset is highly imbalanced, making accuracy an unreliable metric. The focus is on correct evaluation, threshold tuning, and reproducible model training.

This project demonstrates how to design, evaluate, and explain a real-world ML system rather than optimizing leaderboard scores.

---

## Problem Statement
Fraudulent credit card transactions are rare but costly.  
The goal is to accurately identify fraudulent transactions while minimizing missed fraud cases and controlling false alerts.

**Key challenge:** Extreme class imbalance (~0.17% fraud).

---

## Dataset
- Credit Card Fraud Detection dataset
- Transactions anonymized using PCA (`V1`–`V28`)
- Additional features: `Time`, `Amount`
- Target variable: `Class`
  - `1` → Fraud
  - `0` → Legitimate transaction

---

## Approach

### 1. Data Splitting
- Stratified train / validation / test split
- Test set kept untouched until final evaluation
- Prevented data leakage throughout the pipeline

---

### 2. Modeling Strategy
- Pipeline-based training to ensure reproducibility
- Baseline model: **Logistic Regression**
- Class imbalance handled using **class weighting**
- Probability-based predictions (not hard labels)

---

### 3. Evaluation Metrics
Due to extreme class imbalance:
- **Primary metric:** PR-AUC
- **Secondary metrics:** Recall, Precision

Accuracy was intentionally avoided as a decision metric.

---

### 4. Threshold Tuning
- Classification threshold tuned on validation data
- Threshold selected based on recall requirements
- Final threshold frozen before test evaluation

Threshold selection treated as a **business decision**, not a model decision.

---

### 5. Model Explainability
- Global explainability using permutation importance
- Verified that predictions are driven by consistent signals
- Acknowledged limitations due to PCA-transformed features

Explainability used to validate model behavior, not claim causality.

---

## Results (Test Set)

- **PR-AUC:** ~0.63  
- **Recall:** High (fraud-focused)  
- **Precision:** Controlled based on chosen threshold  

This represents a significant improvement over the baseline fraud rate and demonstrates strong ranking capability in an imbalanced setting.

---

## Repository Structure

```
credit-card-fraud-ml/
├── data/
│ └── creditcard.csv
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_training.ipynb
│ └── 03_evaluation.ipynb
├── src/
│ ├── preprocessing.py
│ ├── train.py
│ └── evaluate.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Key Learnings
- Accuracy is misleading for imbalanced datasets
- PR-AUC is more informative for rare-event detection
- Threshold tuning is critical for business alignment
- Pipelines prevent data leakage and ensure reproducibility
- Explainability builds trust and validates model behavior

---

## Limitations & Future Work
- PCA features limit semantic interpretability
- Model performance depends on threshold selection
- Future improvements could include:
  - Gradient boosting models (XGBoost)
  - Advanced imbalance handling
  - Monitoring & deployment pipelines

---

## Interview Summary
> Built an end-to-end fraud detection ML system with proper handling of extreme class imbalance, pipeline-based training, threshold tuning based on business risk, explainability validation, and clean reproducible evaluation.

---
