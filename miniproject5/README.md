# Customer Churn Prediction with Boosting Algorithms

## Overview

This project predicts whether a telecom customer will leave the company (churn). It compares AdaBoost, Gradient Boosting, HistGradientBoosting, and optional XGBoost with a Logistic Regression baseline.

The project also answers a business-cost question: if missing a churner costs more than sending a wasted retention offer, what decision threshold should the company use?

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), by blastchar.

## Problem Definition

- **Problem:** Predict whether a telecom customer will leave within the next month.
- **Why it matters:** Winning a new customer costs more than retaining an existing customer.
- **Task:** Binary classification, where `Churn = Yes` means the customer left.
- **Methods:** AdaBoost, Gradient Boosting, HistGradientBoosting, optional XGBoost, and Logistic Regression.

## Data Understanding

Each row represents one customer. The features include:

- Demographics: gender, SeniorCitizen, Partner, and Dependents
- Account information: tenure, Contract, PaymentMethod, PaperlessBilling, MonthlyCharges, and TotalCharges
- Services: phone, internet, online security, tech support, streaming services, and related add-ons

The target is `Churn` (`Yes` or `No`).

## Data Quality and Cleaning

The initial dataset contains 7,043 rows and 21 columns.

Findings:

- `TotalCharges` is stored as text because 11 rows contain blank values.
- All 11 blank rows have `tenure = 0`, so they represent customers who have not yet been charged.
- `SeniorCitizen` uses numeric values (`0` and `1`) while other categorical fields use `Yes` and `No`.
- `customerID` is only an identifier and carries no predictive value.
- There are no missing values or duplicate customer IDs, but 22 exact duplicate rows are removed during cleaning.

Cleaning decisions:

1. Convert `TotalCharges` to numeric and replace blanks with `0` for zero-tenure customers.
2. Drop `customerID`.
3. Convert `SeniorCitizen` values to `Yes` and `No`.
4. Merge `No internet service` and `No phone service` into `No` for add-on service columns.
5. Encode `Churn` as `1` for `Yes` and `0` for `No`.
6. Remove exact duplicate rows.

## Exploratory Findings

- Churn is approximately 27%, so accuracy alone is misleading. Recall, F1, and ROC-AUC are more informative.
- Month-to-month customers churn more than customers on one-year or two-year contracts.
- Churners are concentrated in the first few months, while retention increases with tenure.
- Churners tend to have higher monthly charges, suggesting possible price sensitivity.
- Fibre-optic customers without tech support have the highest churn rate; tech support is associated with lower churn across internet service groups.
- Tenure and TotalCharges are strongly correlated. Tenure is negatively correlated with churn.

## Approach

Boosting builds many small decision trees sequentially. Each new tree focuses on the mistakes of earlier trees. This approach handles mixed feature types and non-linear patterns well.

Logistic Regression provides a simple, interpretable baseline for determining whether boosting adds value.

- Training split: 80%
- Test split: 20%
- Split method: stratified random split
- Selection metric: ROC-AUC
- Additional metrics: recall and F1 for the churn class

## Model Training

The data uses 5-fold stratified cross-validation for model comparison. Numeric features are standardized and categorical features are one-hot encoded.

Models:

- Logistic Regression baseline
- AdaBoost
- Gradient Boosting
- HistGradientBoosting
- XGBoost, when installed

Gradient Boosting is tuned with randomized search across:

- `n_estimators`: number of trees
- `learning_rate`: contribution from each tree
- `max_depth`: complexity of each tree
- `subsample`: fraction of training rows used by each tree
- `min_samples_leaf`: minimum samples required at each leaf

## Results

The following results were produced by running the project.

| Model | CV ROC-AUC | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Tuned Gradient Boosting | - | 0.802 | 0.662 | 0.516 | 0.580 | 0.842 |
| Logistic Regression baseline | - | 0.803 | 0.662 | 0.522 | 0.583 | 0.840 |
| AdaBoost | - | 0.796 | 0.652 | 0.489 | 0.559 | 0.840 |
| XGBoost | - | 0.796 | 0.647 | 0.508 | 0.569 | 0.839 |
| Gradient Boosting | - | 0.802 | 0.662 | 0.516 | 0.580 | 0.838 |
| HistGradientBoosting | - | 0.794 | 0.642 | 0.505 | 0.565 | 0.834 |

The randomized search selected these tuned parameters:

- `n_estimators`: 300
- `learning_rate`: 0.03
- `max_depth`: 2
- `subsample`: 0.7
- `min_samples_leaf`: 20

### Metric Definitions

- **Accuracy:** The share of all customers predicted correctly. It is insufficient by itself because predicting every customer as retained already achieves approximately 73%.
- **Recall:** The share of actual churners that the model identifies.
- **Precision:** The share of customers flagged as churners who actually churn.
- **F1:** The harmonic mean of precision and recall.
- **ROC-AUC:** The probability that the model ranks a randomly selected churner above a randomly selected retained customer.

Permutation importance shows that contract type, tenure, and charges are among the strongest features.

## Cost-Based Decision Threshold

The project assumes:

- A missed churner (false negative) costs **5 units**.
- A wasted retention offer (false positive) costs **1 unit**.

The threshold is selected with cross-validated predictions on the training set only, keeping the test set untouched.

Using these assumptions:

- Cost-optimal threshold: **0.19**
- Cost with no model: **1860**
- Cost with the default 0.50 threshold: **998**, with 52% recall
- Cost with the 0.19 threshold: **624**, with 85% recall

The lower threshold identifies more churners. It is appropriate when the cost of missing a churner is substantially higher than the cost of a wasted offer.

## Generated Figures

The script saves plots to `figures/`:

1. `01_class_balance.png`
2. `02_contract_churn.png`
3. `03_tenure_hist.png`
4. `04_monthly_charges_box.png`
5. `05_internet_techsupport.png`
6. `06_correlation.png`
7. `07_confusion_roc.png`
8. `08_feature_importance.png`
9. `09_threshold_cost.png`

## Running the Project

Install the dependencies:

```powershell
python -m pip install numpy pandas matplotlib scikit-learn kagglehub "kagglehub[pandas-datasets]"
```

XGBoost is optional:

```powershell
python -m pip install xgboost
```

Run the script:

```powershell
cd C:\Users\manvi\OneDrive\Desktop\unlox\miniproject5
$env:MPLBACKEND="Agg"
python .\churn_boosting_project.py
```

The script first tries to download the dataset with `kagglehub`. If downloading fails, place `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to the script.

## Limitations

- The dataset is a single snapshot and has no time dimension.
- The 5-unit false-negative cost and 1-unit false-positive cost are assumptions.
- The dataset comes from one telecom provider, so the results may not generalize to every market.

## Future Improvements

- Try SHAP for per-customer explanations.
- Compare LightGBM and CatBoost.
- Handle class imbalance with class weights or SMOTE.
- Use real retention costs and customer lifetime value.
