# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor  # Use XGBClassifier if predicting signal (buy/sell)
from sklearn.metrics import mean_squared_error, r2_score
import joblib  # For saving the trained model

# Step 1: Load cleaned dataset
data_path = "../data/bitcoin_cleaned.csv"
df = pd.read_csv(data_path)

# Step 2: Select features and target
# Example: Predict 'Close' price using other numerical columns
target_column = 'Close'
feature_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
feature_columns.remove(target_column)  # Remove target from features

X = df[feature_columns]
y = df[target_column]

# Step 3: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Initialize and train XGBoost model
model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

# Step 5: Make predictions and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Mean Squared Error: {mse}")
print(f"Model R2 Score: {r2}")

# Step 6: Save the trained model
model_path = "../models/xgboost_model.pkl"
joblib.dump(model, model_path)
print(f"Trained model saved at {model_path}")
