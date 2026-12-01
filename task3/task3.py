import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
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

results = []   # for the results table: [model name, validation score]


# ================= Part 1: 4 classifiers =================
print("Part 1: Classifiers")

# 1. Logistic Regression
log_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])
log_pipe.fit(X_train, y_train)
results.append(["Logistic Regression", log_pipe.score(X_val, y_val)])

# 2. Decision Tree (depth 5, the best depth from Task 1)
tree_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", DecisionTreeClassifier(max_depth=5, random_state=42))
])
tree_pipe.fit(X_train, y_train)
results.append(["Decision Tree", tree_pipe.score(X_val, y_val)])

# 3. Random Forest with OOB score
rf_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42))
])
rf_pipe.fit(X_train, y_train)
results.append(["Random Forest", rf_pipe.score(X_val, y_val)])
print("Random Forest OOB score:", round(rf_pipe.named_steps["model"].oob_score_, 3))

# 4. XGBoost with early stopping on the validation set
preprocessor.fit(X_train)
X_val_ready = preprocessor.transform(X_val)   # validation data in the same format

xgb_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", XGBClassifier(n_estimators=500, learning_rate=0.05,
                            early_stopping_rounds=20, random_state=42))
])
xgb_pipe.fit(X_train, y_train,
             model__eval_set=[(X_val_ready, y_val)], model__verbose=False)
results.append(["XGBoost", xgb_pipe.score(X_val, y_val)])
print("XGBoost stopped at tree:", xgb_pipe.named_steps["model"].best_iteration + 1)


# ================= Part 2: predict_proba vs predict =================
print("\nPart 2: predict_proba vs predict (Logistic Regression, 5 rows)")
proba = log_pipe.predict_proba(X_val.head(5))
pred = log_pipe.predict(X_val.head(5))

for i in range(5):
    print("P(default) =", round(proba[i][1], 3), "-> predict =", pred[i])


# ================= Part 3: top 5 important features =================

feature_names = preprocessor.get_feature_names_out()

# Random Forest
forest = rf_pipe.named_steps["model"]
rf_numbers = forest.feature_importances_
rf_imp = pd.Series(rf_numbers, index=feature_names)
rf_top5 = rf_imp.sort_values(ascending=False).head(5)

print("\nPart 3: Top 5 features - Random Forest")
print(rf_top5.round(3))

# XGBoost
xgb_model = xgb_pipe.named_steps["model"]
xgb_numbers = xgb_model.feature_importances_
xgb_imp = pd.Series(xgb_numbers, index=feature_names)
xgb_top5 = xgb_imp.sort_values(ascending=False).head(5)

print("\nTop 5 features - XGBoost")
print(xgb_top5.round(3))


# ================= Part 4: predict the loan amount =================
print("\nPart 4: Predict loan amount with Linear, Ridge and Lasso")

# number columns only (loan_amnt is the answer now, income_to_loan uses it, so both are left out)
reg_cols = ["term", "int_rate", "annual_inc", "dti", "revol_util",
            "issue_month", "issue_year", "log_income"]

X_train_reg = X_train[reg_cols]
X_val_reg = X_val[reg_cols]
y_train_reg = X_train["loan_amnt"]
y_val_reg = X_val["loan_amnt"]

reg_models = [["Linear", LinearRegression()],
              ["Ridge", Ridge(alpha=1.0)],
              ["Lasso", Lasso(alpha=200)]]

coef_table = pd.DataFrame(index=reg_cols)

for name, model in reg_models:
    reg_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    reg_pipe.fit(X_train_reg, y_train_reg)
    r2 = reg_pipe.score(X_val_reg, y_val_reg)
    results.append([name + " Regression (R2)", r2])
    coef_table[name] = reg_pipe.named_steps["model"].coef_

print(coef_table.round(1))
print("Lasso zero coefficients:", (coef_table["Lasso"] == 0).sum())


# ================= Part 5: K-Means customer segments =================
print("\nPart 5: K-Means on log_income, loan_amnt, int_rate")
km_cols = ["log_income", "loan_amnt", "int_rate"]
km_data = StandardScaler().fit_transform(X_train[km_cols])

k_values = [2, 3, 4, 5, 6, 7, 8]
inertias = []
silhouettes = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(km_data)
    sil = silhouette_score(km_data, labels, sample_size=5000, random_state=42)
    inertias.append(km.inertia_)
    silhouettes.append(sil)
    print("k =", k, " silhouette =", round(sil, 3))

# elbow and silhouette plot
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(k_values, inertias, marker="o")
plt.xlabel("k (number of clusters)")
plt.ylabel("Inertia")
plt.title("Elbow curve")

plt.subplot(1, 2, 2)
plt.plot(k_values, silhouettes, marker="o")
plt.xlabel("k (number of clusters)")
plt.ylabel("Silhouette score")
plt.title("Silhouette scores")

plt.savefig("task3/kmeans_elbow_silhouette.png")
plt.show()

# describe the segments with k = 3
km = KMeans(n_clusters=3, random_state=42, n_init=10)
segments = X_train[["annual_inc", "loan_amnt", "int_rate"]].copy()
segments["segment"] = km.fit_predict(km_data)

print("\nAverage values in each segment (k = 3):")
print(segments.groupby("segment").mean().round(1))
print("Segment 0: lower income, small loans, medium interest")
print("Segment 1: high income, big loans, highest interest")
print("Segment 2: middle income, small loans, low interest (safest)")


# ================= Results table =================
print("\nResults table")
print("Model                        | Validation score")
for name, score in results:
    print(name.ljust(28), "|", round(score, 3))