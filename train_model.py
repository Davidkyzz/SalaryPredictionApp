import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# LOAD DATASET

df = pd.read_csv("salary_prediction_dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# REMOVE UNNECESSARY COLUMN

if "employee_id" in df.columns:
    df.drop("employee_id", axis=1, inplace=True)

# SEPARATE FEATURES & TARGET


X = df.drop("monthly_salary_ngn", axis=1)
y = df["monthly_salary_ngn"]

# CONVERT CATEGORICAL DATA


categorical_columns = [
    "education_level",
    "department",
    "location",
    "employment_type",
    "job_level"
]

X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True
)

# SPLIT DATASET


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# TRAIN MODEL

model = LinearRegression()

model.fit(X_train, y_train)


# TEST MODEL

score = model.score(X_test, y_test)

print("\nModel Accuracy (R²):", round(score, 3))


# SAVE MODEL

joblib.dump(model, "salary_model.pkl")

# Save feature names
joblib.dump(X.columns.tolist(), "columns.pkl")

print("\nModel saved successfully!")

print("Training columns saved successfully!")