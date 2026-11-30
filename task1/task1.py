import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ---------------- Part 1: split the data (60/20/20) ----------------
df = pd.read_csv("loan_clean.csv")
print("Rows and columns:", df.shape)

X = df.drop("default", axis=1)
y = df["default"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print("Train size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))

print("Default rate in train:", round(y_train.mean(), 2))
print("Default rate in validation:", round(y_val.mean(), 2))
print("Default rate in test:", round(y_test.mean(), 2))

# ---------------- Part 2: show overfitting ----------------
# use only the number columns for now (text columns are handled in Task 2)
num_cols = ["loan_amnt", "term", "int_rate", "annual_inc", "dti", "revol_util"]

X_train_num = X_train[num_cols]
X_val_num = X_val[num_cols]

# fill the empty boxes with the middle value (median) from TRAIN only
train_median = X_train_num.median()
X_train_num = X_train_num.fillna(train_median)
X_val_num = X_val_num.fillna(train_median)

depths = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

print("\nPart 2: Decision Tree - train vs validation accuracy")
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    tree.fit(X_train_num, y_train)

    train_acc = tree.score(X_train_num, y_train)
    val_acc = tree.score(X_val_num, y_val)

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print("Depth", d, ": train", round(train_acc, 2), "val", round(val_acc, 2))

# draw the graph
depth_names = ["1", "3", "5", "10", "None"]
plt.plot(depth_names, train_scores, marker="o", label="Train")
plt.plot(depth_names, val_scores, marker="o", label="Validation")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Overfitting: Train vs Validation Accuracy")
plt.legend()
plt.savefig("task1/overfitting.png")
plt.show()

# ---------------- Part 3: 5-fold cross-validation ----------------
log_model = LogisticRegression(max_iter=1000)
cv_scores = cross_val_score(log_model, X_train_num, y_train, cv=5)

print("\nPart 3: Logistic Regression 5-fold cross-validation")
print("5 scores:", cv_scores.round(3))
print("CV:", round(cv_scores.mean(), 3), "+/-", round(cv_scores.std(), 4))

# ---------------- Part 4: data leakage ----------------
print("\nPart 4: Data leakage")

# WRONG way: scaler learns from ALL the data (train + val + test)
# (this is the same as scaling before the split)
X_all_num = X[num_cols].fillna(X[num_cols].median())
wrong_scaler = StandardScaler()
wrong_scaler.fit(X_all_num)
X_train_wrong = wrong_scaler.transform(X_train_num)
X_val_wrong = wrong_scaler.transform(X_val_num)

model_wrong = LogisticRegression(max_iter=1000)
model_wrong.fit(X_train_wrong, y_train)

# RIGHT way: scaler learns from TRAIN only
right_scaler = StandardScaler()
right_scaler.fit(X_train_num)
X_train_right = right_scaler.transform(X_train_num)
X_val_right = right_scaler.transform(X_val_num)

model_right = LogisticRegression(max_iter=1000)
model_right.fit(X_train_right, y_train)

print("Average income used by wrong scaler:", round(wrong_scaler.mean_[3], 2))
print("Average income used by right scaler:", round(right_scaler.mean_[3], 2))
print("Validation accuracy (wrong way):", round(model_wrong.score(X_val_wrong, y_val), 4))
print("Validation accuracy (right way):", round(model_right.score(X_val_right, y_val), 4))

