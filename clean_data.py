import pandas as pd

# Job 1: load the file and remove loans that are still running
df = pd.read_csv("loan.csv", low_memory=False)
print("Original shape:", df.shape)
df = df[df["loan_status"] != "Current"]

# Job 2: make the answer column (1 = did not pay back, 0 = paid back)
df["default"] = 0
df.loc[df["loan_status"] == "Charged Off", "default"] = 1

# Job 3: keep only the columns we need
columns = ["loan_amnt", "term", "int_rate", "annual_inc", "dti",
           "revol_util", "grade", "emp_length", "home_ownership",
           "purpose", "issue_d", "default"]
df = df[columns]

# Job 4: change text numbers into real numbers
df["int_rate"] = df["int_rate"].str.replace("%", "").astype(float)
df["revol_util"] = df["revol_util"].str.replace("%", "").astype(float)
df["term"] = df["term"].str.replace("months", "").astype(int)

# save the clean file
df.to_csv("loan_clean.csv", index=False)
print("Clean shape:", df.shape)
print(df.head())
print("Default rate:", round(df["default"].mean(), 2))
print("Missing values:")
print(df.isnull().sum())