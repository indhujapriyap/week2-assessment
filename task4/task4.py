import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from xgboost import XGBClassifier

# ---------------- load and split (same as Task 1) ----------------
df = pd.read_csv("loan_clean.csv")

X = df.drop("default", axis=1)
y = df["default"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)


# ---------------- new features (same as Task 2) ----------------
def add_features(data):
    data = data.copy()
    date = pd.to_datetime(data["issue_d"], format="%b-%y")
    data["issue_month"] = date.dt.month
    data["issue_year"] = date.dt.year
    data["income_to_loan"] = data["annual_inc"] / data["loan_amnt"]
    data["log_income"] = np.log1p(data["annual_inc"])
    data = data.drop("issue_d", axis=1)
    return data


X_train = add_features(X_train)
X_val = add_features(X_val)
X_test = add_features(X_test)


# ---------------- preprocessor (same as Task 2) ----------------
num_cols = ["loan_amnt", "term", "int_rate", "annual_inc", "dti", "revol_util",
            "issue_month", "issue_year", "income_to_loan", "log_income"]
onehot_cols = ["home_ownership", "purpose"]
ordinal_cols = ["grade", "emp_length"]

grade_order = ["A", "B", "C", "D", "E", "F", "G"]
emp_order = ["< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years",
             "6 years", "7 years", "8 years", "9 years", "10+ years"]

num_steps = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

onehot_steps = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

ordinal_steps = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[grade_order, emp_order]))
])

preprocessor = ColumnTransformer([
    ("num", num_steps, num_cols),
    ("onehot", onehot_steps, onehot_cols),
    ("ordinal", ordinal_steps, ordinal_cols)
])


# ---------------- the 4 classifiers (same as Task 3) ----------------
log_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])
log_pipe.fit(X_train, y_train)

tree_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", DecisionTreeClassifier(max_depth=5, random_state=42))
])
tree_pipe.fit(X_train, y_train)

rf_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])
rf_pipe.fit(X_train, y_train)

preprocessor.fit(X_train)
X_val_ready = preprocessor.transform(X_val)
xgb_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", XGBClassifier(n_estimators=500, learning_rate=0.05,
                            early_stopping_rounds=20, random_state=42))
])
xgb_pipe.fit(X_train, y_train,
             model__eval_set=[(X_val_ready, y_val)], model__verbose=False)

models = [["Logistic Regression", log_pipe],
          ["Decision Tree", tree_pipe],
          ["Random Forest", rf_pipe],
          ["XGBoost", xgb_pipe]]


# ================= Part 1: metrics for every classifier =================
print("Part 1: Metrics on the validation set")
for name, model in models:
    pred = model.predict(X_val)
    print("\n" + name)
    print("Accuracy :", round(accuracy_score(y_val, pred), 3))
    print("Precision:", round(precision_score(y_val, pred, zero_division=0), 3))
    print("Recall   :", round(recall_score(y_val, pred), 3))
    print("F1       :", round(f1_score(y_val, pred), 3))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, pred))



# ================= Part 2: ROC curves of 3 models =================
print("\nPart 2: ROC-AUC on the validation set")
plt.figure(figsize=(6, 5))

for name, model in [["Logistic Regression", log_pipe],
                    ["Random Forest", rf_pipe],
                    ["XGBoost", xgb_pipe]]:
    proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, proba)
    auc = roc_auc_score(y_val, proba)
    print(name, "ROC-AUC:", round(auc, 3))
    plt.plot(fpr, tpr, label=name + " (AUC = " + str(round(auc, 3)) + ")")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curves")
plt.legend()
plt.savefig("task4/roc_curves.png")
plt.show()


# ================= Part 3: tuning =================
print("\nPart 3: Hyperparameter tuning")

# GridSearchCV on Random Forest (3 parameters)
rf_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10],
    "model__min_samples_leaf": [1, 5]
}
rf_search = GridSearchCV(
    Pipeline([("preprocess", preprocessor),
              ("model", RandomForestClassifier(random_state=42))]),
    rf_grid, cv=3, scoring="roc_auc", n_jobs=-1)
rf_search.fit(X_train, y_train)
print("Random Forest best parameters:", rf_search.best_params_)
print("Random Forest best CV ROC-AUC:", round(rf_search.best_score_, 3))

# RandomizedSearchCV on XGBoost (n_iter = 15)
xgb_options = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.01, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 1.0]
}
xgb_search = RandomizedSearchCV(
    Pipeline([("preprocess", preprocessor),
              ("model", XGBClassifier(random_state=42))]),
    xgb_options, n_iter=15, cv=3, scoring="roc_auc", random_state=42, n_jobs=-1)
xgb_search.fit(X_train, y_train)
print("XGBoost best parameters:", xgb_search.best_params_)
print("XGBoost best CV ROC-AUC:", round(xgb_search.best_score_, 3))

# pick the better tuned model using the validation set
rf_val_auc = roc_auc_score(y_val, rf_search.predict_proba(X_val)[:, 1])
xgb_val_auc = roc_auc_score(y_val, xgb_search.predict_proba(X_val)[:, 1])
print("Tuned Random Forest validation ROC-AUC:", round(rf_val_auc, 3))
print("Tuned XGBoost validation ROC-AUC:", round(xgb_val_auc, 3))

if xgb_val_auc >= rf_val_auc:
    best_name = "XGBoost (tuned)"
    best_model = xgb_search.best_estimator_
else:
    best_name = "Random Forest (tuned)"
    best_model = rf_search.best_estimator_
print("Best model:", best_name)


# ================= Part 4: threshold for at least 75% recall =================
print("\nPart 4: Choosing a threshold (best model, validation set)")
val_proba = best_model.predict_proba(X_val)[:, 1]

chosen_threshold = 0.5
for t in np.arange(0.50, 0.00, -0.01):
    pred = (val_proba >= t).astype(int)
    if recall_score(y_val, pred) >= 0.75:
        chosen_threshold = t
        break

pred = (val_proba >= chosen_threshold).astype(int)
print("Chosen threshold:", round(chosen_threshold, 2))
print("Recall at this threshold:", round(recall_score(y_val, pred), 3))
print("Precision at this threshold:", round(precision_score(y_val, pred), 3))


# ================= Part 5: regression metrics vs baseline =================
print("\nPart 5: Regression (predict loan amount) vs mean baseline")
reg_cols = ["term", "int_rate", "annual_inc", "dti", "revol_util",
            "issue_month", "issue_year", "log_income"]

reg_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
reg_pipe.fit(X_train[reg_cols], X_train["loan_amnt"])
reg_pred = reg_pipe.predict(X_val[reg_cols])

# baseline: always guess the average loan amount from train
baseline_pred = np.full(len(X_val), X_train["loan_amnt"].mean())

y_true = X_val["loan_amnt"]
print("Linear Regression -> MAE:", round(mean_absolute_error(y_true, reg_pred)),
      " RMSE:", round(np.sqrt(mean_squared_error(y_true, reg_pred))),
      " R2:", round(r2_score(y_true, reg_pred), 3))
print("Mean baseline     -> MAE:", round(mean_absolute_error(y_true, baseline_pred)),
      " RMSE:", round(np.sqrt(mean_squared_error(y_true, baseline_pred))),
      " R2:", round(r2_score(y_true, baseline_pred), 3))


# ================= Part 6: final test (only once!) =================
print("\nPart 6: Final evaluation on the TEST set")
test_proba = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= chosen_threshold).astype(int)

print("Best model:", best_name,
      "| ROC-AUC", round(roc_auc_score(y_test, test_proba), 3),
      "| F1", round(f1_score(y_test, test_pred), 3),
      "| Recall", round(recall_score(y_test, test_pred), 3),
      "| Precision", round(precision_score(y_test, test_pred), 3))