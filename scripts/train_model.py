# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from xgboost import XGBClassifier  # For predicting buy/sell signal
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib  # For saving the trained model

# Step 1: Load cleaned dataset
data_path = "data/bitcoin_cleaned.csv"
df = pd.read_csv(data_path)

# Step 2: Select features and target
# Predict 'Signal' (1=buy, 0=sell) using other numerical columns
target_column = 'Signal'
feature_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
feature_columns.remove(target_column)  # Remove target from features

X = df[feature_columns]
y = df[target_column]

# Step 3: Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Step 3.5: Handle imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"Original training set: {y_train.value_counts()}")
print(f"After SMOTE: {y_train_sm.value_counts()}")

# Step 4: Initialize and train XGBoost classifier
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
model.fit(X_train_sm, y_train_sm)

# Step 4.5: Cross-validation
cv_scores = cross_val_score(model, X_train_sm, y_train_sm, cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean()}")

# Step 5: Make predictions and evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, zero_division=0)

print(f"Model Accuracy: {accuracy}")
print("Classification Report:")
print(report)

# Step 6: Save the trained model
model_path = "models/xgboost_signal_model.pkl"
joblib.dump(model, model_path)
print(f"Trained model saved at {model_path}")
