# 1. Linear Regression - House Price Prediction
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("House_Price_Prediction_Dataset.csv")

# Drop Id column (not a useful feature)
df = df.drop("Id", axis=1)

# Convert categorical columns (Location, Condition, Garage) to numeric
df = pd.get_dummies(df, columns=["Location", "Condition", "Garage"], drop_first=True)

# Features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
