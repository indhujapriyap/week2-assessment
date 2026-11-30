import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# ---------------- load and split (same as Task 1) ----------------
df = pd.read_csv("loan_clean.csv")

X = df.drop("default", axis=1)
y = df["default"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)


# ---------------- Part 1: create 3+ new features ----------------
def add_features(data):
    data = data.copy()

    # 1. date decomposition: "Dec-11" -> month 12, year 2011
    date = pd.to_datetime(data["issue_d"], format="%b-%y")
    data["issue_month"] = date.dt.month
    data["issue_year"] = date.dt.year

    # 2. interaction: income compared to the loan amount
    data["income_to_loan"] = data["annual_inc"] / data["loan_amnt"]

    # 3. log transform: annual_inc is skewed (a few very big incomes)
    data["log_income"] = np.log1p(data["annual_inc"])

    data = data.drop("issue_d", axis=1)
    return data


X_train = add_features(X_train)
X_val = add_features(X_val)
X_test = add_features(X_test)


# ---------------- Part 2: group the columns ----------------
num_cols = ["loan_amnt", "term", "int_rate", "annual_inc", "dti", "revol_util",
            "issue_month", "issue_year", "income_to_loan", "log_income"]
onehot_cols = ["home_ownership", "purpose"]
ordinal_cols = ["grade", "emp_length"]

grade_order = ["A", "B", "C", "D", "E", "F", "G"]
emp_order = ["< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years",
             "6 years", "7 years", "8 years", "9 years", "10+ years"]


# ---------------- Part 3: small pipelines for each column group ----------------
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


# ---------------- Part 4: full pipeline ----------------
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
print("Pipeline CV accuracy (SimpleImputer):", round(cv_scores.mean(), 3))


# ---------------- Part 5: try KNNImputer on the numeric columns ----------------
knn_num_steps = Pipeline([
    ("imputer", KNNImputer(n_neighbors=5)),
    ("scaler", StandardScaler())
])

knn_preprocessor = ColumnTransformer([
    ("num", knn_num_steps, num_cols),
    ("onehot", onehot_steps, onehot_cols),
    ("ordinal", ordinal_steps, ordinal_cols)
])

knn_pipeline = Pipeline([
    ("preprocess", knn_preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

knn_scores = cross_val_score(knn_pipeline, X_train, y_train, cv=5)
print("Pipeline CV accuracy (KNNImputer):", round(knn_scores.mean(), 3))


# ---------------- Part 6: train, save with joblib, load, predict ----------------
pipeline.fit(X_train, y_train)

joblib.dump(pipeline, "task2/loan_pipeline.joblib")
print("Pipeline saved")

loaded_pipeline = joblib.load("task2/loan_pipeline.joblib")
print("Pipeline loaded")

# 3 new customers (values typed by hand, in the same raw format as loan_clean.csv)
new_rows = pd.DataFrame({
    "loan_amnt": [5000, 25000, 12000],
    "term": [36, 60, 36],
    "int_rate": [7.5, 22.0, 12.0],
    "annual_inc": [90000, 20000, 50000],
    "dti": [5.0, 28.0, 15.0],
    "revol_util": [20.0, 95.0, np.nan],
    "grade": ["A", "G", "B"],
    "emp_length": ["10+ years", "< 1 year", np.nan],
    "home_ownership": ["MORTGAGE", "RENT", "OWN"],
    "purpose": ["car", "small_business", "credit_card"],
    "issue_d": ["Jan-11", "Mar-11", "Jun-11"]
})

new_rows = add_features(new_rows)
predictions = loaded_pipeline.predict(new_rows)
print("Predictions for 3 new rows:", predictions)