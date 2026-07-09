import pandas as pd
from joblib import dump
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("BostonHousing.csv")

# Features and target
X = df.drop("medv", axis=1)
y = df["medv"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
dump(model, "model.joblib")

print("Model saved successfully!")