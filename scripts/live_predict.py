import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import time
from datetime import datetime
import matplotlib.pyplot as plt

# Load trained model
model_path = "models/xgboost_signal_model.pkl"
model = joblib.load(model_path)

# Load historical cleaned data
cleaned_path = "data/bitcoin_cleaned.csv"
df = pd.read_csv(cleaned_path)
df['Date'] = pd.to_datetime(df['Date'])

# Function to add indicators (same as preprocessing)
def add_indicators(df):
    df = df.copy()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['EMA_20'] = df['Close'].ewm(span=20).mean()

    def calculate_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    df['RSI_14'] = calculate_rsi(df['Close'], 14)

    ema12 = df['Close'].ewm(span=12).mean()
    ema26 = df['Close'].ewm(span=26).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    df['Daily_Change'] = df['Close'] - df['Open']  # Recalculate if needed

    return df

# Add indicators to historical if not present
df = add_indicators(df)

# Feature columns
feature_columns = [col for col in df.columns if col not in ['Date', 'Signal', 'Adj_Close'] and df[col].dtype in ['float64', 'int64']]

print("Starting real-time prediction... Press Ctrl+C to stop.")

# Set up interactive plot
plt.ion()
plt.figure(figsize=(12, 6))

while True:
    try:
        # Fetch latest Bitcoin price from Yahoo Finance
        ticker = yf.Ticker('BTC-USD')
        current_price = ticker.fast_info['lastPrice']
        current_time = datetime.now()

        # Update the last row's Close with current price
        df.iloc[-1, df.columns.get_loc('Close')] = current_price
        # Update High and Low if needed, but for simplicity, just update Close
        # Recalculate indicators for the entire df to update the last row
        df = add_indicators(df)

        # Predict for the last row
        if not df[feature_columns].iloc[-1].isnull().any():
            last_features = df[feature_columns].iloc[-1:].fillna(df[feature_columns].mean()).values  # Fill NaN if any
            pred = model.predict(last_features)[0]
            signal_label = 'Buy' if pred == 1 else 'Sell'
            timestamp = current_time.strftime('%Y-%m-%d %H:%M:%S')
            print(f"{timestamp} - Close: {current_price:.2f}, Predicted Signal: {signal_label}")

            # Add predicted signal to df
            df['Predicted_Signal'] = model.predict(df[feature_columns].fillna(df[feature_columns].mean()).values)
            df['Predicted_Signal_Label'] = df['Predicted_Signal'].map({1: 'Buy', 0: 'Sell'})

            # Update the chart
            plt.clf()
            plt.plot(df['Date'], df['Close'], label='Close Price', color='blue')
            buy_signals = df[df['Predicted_Signal'] == 1]
            sell_signals = df[df['Predicted_Signal'] == 0]
            plt.scatter(buy_signals['Date'], buy_signals['Close'], marker='^', color='green', label='Buy Signal', s=50)
            plt.scatter(sell_signals['Date'], sell_signals['Close'], marker='v', color='red', label='Sell Signal', s=50)
            plt.legend()
            plt.title('Real-Time Bitcoin Price with Buy/Sell Signals')
            plt.xlabel('Date')
            plt.ylabel('Price (USD)')
            plt.xticks(rotation=45)
            plt.xlim(df['Date'].max() - pd.Timedelta(days=30), df['Date'].max())  # Zoom to last 30 days
            plt.tight_layout()
            plt.draw()
            plt.pause(0.1)

            # Save to CSV
            df.to_csv("outputs/bitcoin_predictions.csv", index=False)
        else:
            print(f"{current_time.strftime('%Y-%m-%d %H:%M:%S')} - Waiting for sufficient data for indicators.")

    except Exception as e:
        print(f"Error fetching live data: {e}")

    time.sleep(60)  # Wait 1 minute
