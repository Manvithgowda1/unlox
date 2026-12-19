

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, cross_val_predict,
                                     RandomizedSearchCV)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def save_show(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150)
    plt.show()

try:
    import kagglehub
    from kagglehub import KaggleDatasetAdapter
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "blastchar/telco-customer-churn",
        "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
except Exception as e:
    print("kagglehub load failed, using local CSV instead:", e)
    df = pd.read_csv(DATA_PATH)
print("Shape (rows, columns):", df.shape)
display(df.head()) if "display" in globals() else print(df.head())
print(df.dtypes)

print("Missing values (NaN):\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate customerIDs:", df["customerID"].duplicated().sum())

tc_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
bad = df[tc_numeric.isna()]
print("\nRows where TotalCharges is not a number:", len(bad))
print(bad[["customerID", "tenure", "MonthlyCharges", "TotalCharges"]].head(11))

print("\nSummary statistics:")
print(df[["tenure", "MonthlyCharges"]].describe())

data = df.copy()

data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
assert (data.loc[data["TotalCharges"].isna(), "tenure"] == 0).all()
data["TotalCharges"] = data["TotalCharges"].fillna(0)

data = data.drop(columns=["customerID"])

data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"})

for col in ["MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies"]:
    data[col] = data[col].replace({"No internet service": "No",
                                   "No phone service": "No"})

data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})

before = len(data)
data = data.drop_duplicates()
print(f"Rows removed as duplicates: {before - len(data)}")
print("Clean shape:", data.shape, "| Missing values left:", data.isna().sum().sum())

counts = data["Churn"].value_counts().sort_index()
plt.figure(figsize=(4.5, 4))
plt.bar(["Stayed", "Churned"], counts.values, color=["#4C9F70", "#D9534F"])
for i, v in enumerate(counts.values):
    plt.text(i, v, f"{v}\n({v/len(data):.1%})", ha="center", va="bottom")
plt.title("Viz 1: Churn vs. Retained Customers")
plt.ylabel("Customers")
plt.ylim(0, counts.max() * 1.18)
save_show("01_class_balance")

rate = data.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
plt.figure(figsize=(5.5, 4))
plt.bar(rate.index, rate.values * 100, color="#E8A33D")
for i, v in enumerate(rate.values):
    plt.text(i, v * 100 + 0.5, f"{v:.1%}", ha="center")
plt.title("Viz 2: Churn Rate by Contract Type")
plt.ylabel("Churn rate (%)")
save_show("02_contract_churn")

plt.figure(figsize=(6.5, 4))
plt.hist(data.loc[data.Churn == 0, "tenure"], bins=30, alpha=0.65,
         label="Stayed", color="#4C9F70")
plt.hist(data.loc[data.Churn == 1, "tenure"], bins=30, alpha=0.65,
         label="Churned", color="#D9534F")
plt.xlabel("Tenure (months)")
plt.ylabel("Customers")
plt.title("Viz 3: Tenure Distribution by Churn")
plt.legend()
save_show("03_tenure_hist")

plt.figure(figsize=(5, 4))
plt.boxplot([data.loc[data.Churn == 0, "MonthlyCharges"],
             data.loc[data.Churn == 1, "MonthlyCharges"]],
            patch_artist=True, boxprops=dict(facecolor="#CFE3F5"))
plt.xticks([1, 2], ["Stayed", "Churned"])
plt.ylabel("Monthly charges")
plt.title("Viz 4: Monthly Charges by Churn")
save_show("04_monthly_charges_box")

pivot = (data.pivot_table(index="InternetService", columns="TechSupport",
                          values="Churn", aggfunc="mean") * 100)
ax = pivot.plot(kind="bar", figsize=(6.5, 4), color=["#D9534F", "#4C9F70"])
ax.set_ylabel("Churn rate (%)")
ax.set_title("Viz 5: Churn Rate by Internet Service & Tech Support")
plt.xticks(rotation=0)
plt.legend(title="Tech support")
save_show("05_internet_techsupport")

num_corr = data[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].corr()
plt.figure(figsize=(5, 4))
plt.imshow(num_corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
labels = num_corr.columns
plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
plt.yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        plt.text(j, i, f"{num_corr.iloc[i, j]:.2f}", ha="center", va="center")
plt.title("Viz 6: Correlation Heatmap (numeric)")
save_show("06_correlation")

X = data.drop(columns="Churn")
y = data["Churn"]
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "Test:", X_test.shape)

def make_pipe(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         cat_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Logistic Regression (baseline)": LogisticRegression(max_iter=1000),
    "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5,
                                   random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        eval_metric="logloss", random_state=RANDOM_STATE)
except ImportError:
    print("xgboost not installed -> skipping (pip install xgboost to add it)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, model in models.items():
    scores = cross_val_score(make_pipe(model), X_train, y_train, cv=cv,
                             scoring="roc_auc")
    rows.append({"Model": name, "CV ROC-AUC (mean)": scores.mean(),
                 "CV ROC-AUC (std)": scores.std()})
cv_results = pd.DataFrame(rows).sort_values("CV ROC-AUC (mean)",
                                            ascending=False)
print(cv_results.round(4).to_string(index=False))

param_dist = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__min_samples_leaf": [1, 5, 20],
}
search = RandomizedSearchCV(
    make_pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
    param_distributions=param_dist, n_iter=15, cv=3, scoring="roc_auc",
    random_state=RANDOM_STATE, n_jobs=-1)
search.fit(X_train, y_train)
best_model = search.best_estimator_
print("Best params:", search.best_params_)
print("Best CV ROC-AUC:", round(search.best_score_, 4))

def evaluate(pipe, name, threshold=0.5):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {"Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, proba)}

results = []
for name, model in models.items():
    pipe = make_pipe(model).fit(X_train, y_train)
    results.append(evaluate(pipe, name))
results.append(evaluate(best_model, "Tuned Gradient Boosting"))
results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print(results_df.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_estimator(
    best_model, X_test, y_test, display_labels=["Stayed", "Churned"],
    cmap="Blues", ax=ax[0], colorbar=False)
ax[0].set_title("Confusion Matrix (threshold 0.5)")
RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax[1],
                               name="Tuned GB")
ax[1].plot([0, 1], [0, 1], "k--", label="Random guess")
ax[1].legend()
ax[1].set_title("ROC Curve")
save_show("07_confusion_roc")
print(classification_report(y_test, best_model.predict(X_test),
                            target_names=["Stayed", "Churned"]))

perm = permutation_importance(best_model, X_test, y_test, scoring="roc_auc",
                              n_repeats=10, random_state=RANDOM_STATE,
                              n_jobs=-1)
imp = (pd.Series(perm.importances_mean, index=X_test.columns)
       .sort_values(ascending=True).tail(10))
plt.figure(figsize=(6.5, 4.5))
plt.barh(imp.index, imp.values, color="#4A78B5")
plt.xlabel("Drop in ROC-AUC when feature is shuffled")
plt.title("Viz 8: Top 10 Most Important Features")
save_show("08_feature_importance")

COST_FN, COST_FP = 5, 1

def total_cost(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return fn * COST_FN + fp * COST_FP

oof = cross_val_predict(best_model, X_train, y_train, cv=5,
                        method="predict_proba")[:, 1]
grid = np.arange(0.05, 0.96, 0.01)
costs = [total_cost(y_train, (oof >= t).astype(int)) for t in grid]
best_t = grid[int(np.argmin(costs))]
print(f"Cost-optimal threshold (from training data): {best_t:.2f}")

plt.figure(figsize=(6, 4))
plt.plot(grid, costs, color="#7A4FB5")
plt.axvline(best_t, color="red", ls="--", label=f"best = {best_t:.2f}")
plt.axvline(0.5, color="grey", ls=":", label="default = 0.50")
plt.xlabel("Decision threshold")
plt.ylabel("Total cost (training CV)")
plt.title("Viz 9: Cost vs. Decision Threshold")
plt.legend()
save_show("09_threshold_cost")

proba_test = best_model.predict_proba(X_test)[:, 1]
cost_default = total_cost(y_test, (proba_test >= 0.5).astype(int))
cost_tuned = total_cost(y_test, (proba_test >= best_t).astype(int))
cost_no_model = int(y_test.sum()) * COST_FN
rec_default = recall_score(y_test, (proba_test >= 0.5).astype(int))
rec_tuned = recall_score(y_test, (proba_test >= best_t).astype(int))

print(f"\nTest-set cost with no model (ignore everyone): {cost_no_model}")
print(f"Test-set cost with threshold 0.50:            {cost_default} "
      f"(recall {rec_default:.2f})")
print(f"Test-set cost with threshold {best_t:.2f}:            {cost_tuned} "
      f"(recall {rec_tuned:.2f})")
