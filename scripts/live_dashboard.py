import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import time
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import threading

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
    df['Daily_Change'] = df['Close'] - df['Open']

    return df

# Add indicators to historical
df = add_indicators(df)

# Feature columns
feature_columns = [col for col in df.columns if col not in ['Date', 'Signal', 'Adj_Close'] and df[col].dtype in ['float64', 'int64']]

# Global variable for data
global_df = df.copy()

def update_data():
    global global_df
    while True:
        try:
            # Fetch latest Bitcoin price
            ticker = yf.Ticker('BTC-USD')
            current_price = ticker.fast_info['lastPrice']
            current_time = datetime.now()

            # Update the last row's Close with current price
            global_df.iloc[-1, global_df.columns.get_loc('Close')] = current_price
            global_df = add_indicators(global_df)

            # Predict for the last row
            if not global_df[feature_columns].iloc[-1].isnull().any():
                last_features = global_df[feature_columns].iloc[-1:].fillna(global_df[feature_columns].mean()).values
                pred = model.predict(last_features)[0]
                global_df.loc[global_df.index[-1], 'Predicted_Signal'] = pred
                global_df.loc[global_df.index[-1], 'Predicted_Signal_Label'] = 'Buy' if pred == 1 else 'Sell'

                # Predict for all
                global_df['Predicted_Signal'] = model.predict(global_df[feature_columns].fillna(global_df[feature_columns].mean()).values)
                global_df['Predicted_Signal_Label'] = global_df['Predicted_Signal'].map({1: 'Buy', 0: 'Sell'})

                # Save to CSV
                global_df.to_csv("outputs/bitcoin_predictions.csv", index=False)

                print(f"{current_time.strftime('%Y-%m-%d %H:%M:%S')} - Close: {current_price:.2f}, Predicted Signal: {global_df['Predicted_Signal_Label'].iloc[-1]}")

        except Exception as e:
            print(f"Error fetching live data: {e}")

        time.sleep(60)  # Update every minute

# Start data update thread
threading.Thread(target=update_data, daemon=True).start()

# Dash app
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Real-Time Bitcoin Price with Buy/Sell Signals", style={'textAlign': 'center'}),
    dcc.Graph(id='live-graph'),
    dcc.Interval(
        id='interval-component',
        interval=60*1000,  # in milliseconds
        n_intervals=0
    )
])

@app.callback(Output('live-graph', 'figure'),
              [Input('interval-component', 'n_intervals')])
def update_graph(n):
    # Use last 60 days
    end_date = global_df['Date'].max()
    start_date = end_date - pd.Timedelta(days=60)
    plot_df = global_df[global_df['Date'] >= start_date].copy()

    # Identify consecutive decreasing periods (e.g., 3+ consecutive decreases)
    decreasing_periods = []
    in_decrease = False
    start_idx = None
    for i in range(1, len(plot_df)):
        if plot_df['Close'].iloc[i] < plot_df['Close'].iloc[i-1]:
            if not in_decrease:
                in_decrease = True
                start_idx = i - 1
        else:
            if in_decrease and i - start_idx >= 3:  # At least 3 consecutive decreases
                decreasing_periods.append((plot_df['Date'].iloc[start_idx], plot_df['Date'].iloc[i-1]))
            in_decrease = False

    # If still decreasing at end
    if in_decrease and len(plot_df) - start_idx >= 3:
        decreasing_periods.append((plot_df['Date'].iloc[start_idx], plot_df['Date'].iloc[-1]))

    fig = go.Figure()

    # Close price line
    fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Close'],
                             mode='lines',
                             name='Close Price',
                             line=dict(color='blue')))

    # Buy signals
    buy_signals = plot_df[plot_df['Predicted_Signal'] == 1]
    fig.add_trace(go.Scatter(x=buy_signals['Date'], y=buy_signals['Close'],
                             mode='markers',
                             marker=dict(symbol='triangle-up', size=10, color='green'),
                             name='Buy Signal',
                             hovertemplate='<b>Buy</b><br>Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'))

    # Sell signals
    sell_signals = plot_df[plot_df['Predicted_Signal'] == 0]
    fig.add_trace(go.Scatter(x=sell_signals['Date'], y=sell_signals['Close'],
                             mode='markers',
                             marker=dict(symbol='triangle-down', size=10, color='red'),
                             name='Sell Signal',
                             hovertemplate='<b>Sell</b><br>Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'))

    # Shade decreasing periods
    for start, end in decreasing_periods:
        fig.add_vrect(x0=start, x1=end, fillcolor="red", opacity=0.2,
                      layer="below", line_width=0, name="Down Period")

    fig.update_layout(
        title='Real-Time Bitcoin Price with Buy/Sell Signals (Last 60 Days)',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        template='plotly_white',
        height=600,
        showlegend=True
    )

    fig.update_xaxes(rangeslider_visible=True)  # For zooming and panning

    return fig

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=8050)
