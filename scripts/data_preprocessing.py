# Import necessary libraries
import pandas as pd
import numpy as np
import yfinance as yf

# Step 1: Fetch full historical data using yfinance
print("Fetching full historical Bitcoin data...")
btc = yf.download('BTC-USD', start='2014-01-01', end=pd.Timestamp.today().strftime('%Y-%m-%d'))
df = btc.reset_index()
df.columns = df.columns.droplevel(1)  # Remove multi-index
df.rename(columns={'Adj Close': 'Adj_Close'}, inplace=True)
print(f"Fetched {len(df)} rows of data.")

# Step 2: Quick look at the data
print("First 5 rows of the dataset:")
print(df.head())
print("\nDataset info:")
print(df.info())
print("\nMissing values in each column:")
print(df.isnull().sum())

# Step 3: Handle missing values
# Here we fill missing numeric values with mean, you can change strategy
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Optional: Drop unnecessary columns (if any)
# df = df.drop(['ColumnName'], axis=1)

# Step 4: Feature Engineering (example: calculate daily change)
if 'Close' in df.columns and 'Open' in df.columns:
    df['Daily_Change'] = df['Close'] - df['Open']

# Step 4.5: Add technical indicators
print("Adding technical indicators...")
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['EMA_20'] = df['Close'].ewm(span=20).mean()

# RSI calculation
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['RSI_14'] = calculate_rsi(df['Close'], 14)

# MACD calculation
ema12 = df['Close'].ewm(span=12).mean()
ema26 = df['Close'].ewm(span=26).mean()
df['MACD'] = ema12 - ema26
df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

# Step 5: Create buy/sell signal (1 if next Close > current Close, else 0)
df['Signal'] = (df['Close'].shift(-1) > df['Close']).astype(int)

# Drop rows with NaN values (from indicators and last signal)
df.dropna(inplace=True)

# Step 6: Save raw data to bitcoin.csv
raw_data_path = "data/bitcoin.csv"
df.to_csv(raw_data_path, index=False)
print(f"\nRaw dataset saved to {raw_data_path}")

# Save cleaned data (optional)
cleaned_data_path = "data/bitcoin_cleaned.csv"
df.to_csv(cleaned_data_path, index=False)
print(f"Cleaned dataset saved to {cleaned_data_path}")
