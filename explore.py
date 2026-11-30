import pandas as pd

df = pd.read_csv("loan.csv", low_memory=False)

# 1. how big is the file
print("Rows and columns:", df.shape)

# 2. how many columns are completely empty
empty_count = 0
for col in df.columns:
    if df[col].isnull().all():
        empty_count = empty_count + 1
print("Completely empty columns:", empty_count)

# 3. the answer column
print(df["loan_status"].value_counts())

# 4. look at one customer
print(df.iloc[0])
print("\n the columns are :",df.columns)
df.info()