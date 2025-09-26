# Import necessary libraries
import pandas as pd
import joblib

# Step 1: Load cleaned dataset (or new data for prediction)
data_path = "data/bitcoin_cleaned.csv"
df = pd.read_csv(data_path)

# Step 2: Load trained model
model_path = "models/xgboost_signal_model.pkl"
model = joblib.load(model_path)

# Step 3: Select features (same as training)
target_column = 'Signal'
feature_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
if target_column in feature_columns:
    feature_columns.remove(target_column)

X = df[feature_columns]

# Step 4: Generate predictions
predictions = model.predict(X)

# Step 5: Save predictions to outputs folder
df['Predicted_Signal'] = predictions
df['Predicted_Signal_Label'] = df['Predicted_Signal'].map({1: 'Buy', 0: 'Sell'})
output_path = "outputs/bitcoin_predictions.csv"
df.to_csv(output_path, index=False)

print(f"Predictions saved to {output_path}")
print("\nFirst 5 predictions:")
print(df[['Signal', 'Predicted_Signal', 'Predicted_Signal_Label']].head())
