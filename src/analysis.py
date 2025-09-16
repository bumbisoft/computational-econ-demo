import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]
data = pd.read_csv("data/adult.csv", names=columns, sep=",", skipinitialspace=True)

# Quick overview
print("First 5 rows:")
print(data.head())
print("\nSummary statistics:")
print(data.describe())

sns.histplot(data["age"], bins=30)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("outputs/age_distribution.png")
plt.close()

# Simple regression: Predict hours-per-week using age and education-num
X = data[["age", "education-num"]]
X = sm.add_constant(X)  # adds intercept
y = data["hours-per-week"]

model = sm.OLS(y, X).fit()
print("\nRegression results:")
print(model.summary())