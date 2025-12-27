import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import plotly.graph_objects as go
from datetime import timedelta

# --- CONFIGURATION ---
MODEL_PATH = 'models/lstm_model.pth'
SCALER_PATH = 'models/scaler.pkl'
DATA_PATH = 'data/processed/master_table.csv'
SEQUENCE_LENGTH = 7

# --- PAGE SETUP ---
st.set_page_config(page_title="Supply Chain AI", page_icon="📦", layout="wide")

# --- 1. DEFINE THE BRAIN (Must match training structure exactly) ---
class SalesLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, output_size=1):
        super(SalesLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), self.hidden_size) 
        c0 = torch.zeros(1, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# --- 2. LOAD ASSETS (Cached for speed) ---
@st.cache_resource
def load_system():
    # Load Model
    model = SalesLSTM()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval() # Set to evaluation mode (turns off training specific layers)
    
    # Load Scaler
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

@st.cache_data
def load_recent_data():
    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    # Aggregate to daily revenue
    daily = df.groupby('Date')['Revenue'].sum().reset_index().sort_values('Date')
    return daily

try:
    model, scaler = load_system()
    df_daily = load_recent_data()
except FileNotFoundError:
    st.error("⚠️ System Error: Models not found. Please run 'src/train_model.py' first.")
    st.stop()

# --- 3. UI LAYOUT ---
st.title("📦 Supply Chain Demand Forecaster")
st.markdown("**AI Model:** PyTorch LSTM | **Data Source:** SQL Data Warehouse")

col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Control Panel")
    days_to_predict = st.slider("Forecast Horizon (Days)", 1, 30, 7)
    
    st.info("""
    **How it works:**
    The LSTM Neural Network looks at the sequence of the last 7 days of revenue to predict the next day. 
    It then 'walks forward' to predict future days.
    """)

# --- 4. FORECASTING LOGIC (The Beast Part) ---
# We need to grab the LAST 7 days of actual data to start our prediction loop
last_sequence_raw = df_daily['Revenue'].values[-SEQUENCE_LENGTH:]
last_sequence_scaled = scaler.transform(last_sequence_raw.reshape(-1, 1))

# Helper to predict future
future_predictions = []
current_sequence = torch.FloatTensor(last_sequence_scaled).view(1, SEQUENCE_LENGTH, 1)

for _ in range(days_to_predict):
    with torch.no_grad():
        # Predict next step
        pred = model(current_sequence)
        future_predictions.append(pred.item())
        
        # Update sequence: Drop oldest day, add new prediction
        # Reshape pred to [1, 1, 1] to match dimension
        new_step = pred.view(1, 1, 1)
        current_sequence = torch.cat((current_sequence[:, 1:, :], new_step), dim=1)

# Inverse transform to get real Dollar amounts
future_predictions = np.array(future_predictions).reshape(-1, 1)
future_revenue = scaler.inverse_transform(future_predictions)

# Create Future Dates
last_date = df_daily['Date'].max()
future_dates = [last_date + timedelta(days=i+1) for i in range(days_to_predict)]

# --- 5. VISUALIZATION ---
with col2:
    st.subheader("Demand Forecast")
    
    # Combine History and Forecast for the chart
    fig = go.Figure()
    
    # Historical Data (Last 90 Days for clarity)
    history_subset = df_daily.tail(90)
    fig.add_trace(go.Scatter(
        x=history_subset['Date'], 
        y=history_subset['Revenue'],
        mode='lines', 
        name='Historical Revenue',
        line=dict(color='#1f77b4')
    ))
    
    # Forecast Data
    fig.add_trace(go.Scatter(
        x=future_dates, 
        y=future_revenue.flatten(),
        mode='lines+markers', 
        name='AI Forecast',
        line=dict(color='#2ca02c', dash='dash')
    ))
    
    fig.update_layout(
        title="Revenue Projection",
        xaxis_title="Date",
        yaxis_title="Revenue ($)",
        hovermode="x unified",
        template="plotly_white"
    )
    
    st.plotly_chart(fig, use_container_width=True)

# --- 6. EXPORT ---
st.divider()
output_df = pd.DataFrame({'Date': future_dates, 'Predicted_Revenue': future_revenue.flatten()})
st.dataframe(output_df.head(), use_container_width=True)