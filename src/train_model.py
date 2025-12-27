import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import joblib # To save the scaler
import os

# --- CONFIGURATION ---
DATA_PATH = 'data/processed/master_table.csv'
MODEL_PATH = 'models/lstm_model.pth'
SCALER_PATH = 'models/scaler.pkl'
SEQUENCE_LENGTH = 7  # Look back at the past 7 days to predict tomorrow
EPOCHS = 20
LEARNING_RATE = 0.001

print("🧠 INITIALIZING AI TRAINING PIPELINE (PyTorch LSTM)...")

# --- 1. PREPARE DATA ---
# We need to aggregate sales by Date (Total company daily revenue)
# In a real beast mode, you'd do this per store, but let's start with Global Forecasting.
df = pd.read_csv(DATA_PATH)
df['Date'] = pd.to_datetime(df['Date'])
daily_sales = df.groupby('Date')['Revenue'].sum().reset_index()
daily_sales = daily_sales.sort_values('Date')

# Normalize the data (Scale between 0 and 1)
scaler = MinMaxScaler()
sales_data = scaler.fit_transform(daily_sales[['Revenue']])

# Create Sequences (The "Time Series" Magic)
# X = [Day1, Day2, ... Day7], y = [Day8]
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

X, y = create_sequences(sales_data, SEQUENCE_LENGTH)

# Convert to PyTorch Tensors
X_train = torch.FloatTensor(X)
y_train = torch.FloatTensor(y)

print(f"   -> Created {len(X_train)} training sequences.")

# --- 2. BUILD THE MODEL (The "Brain") ---
class SalesLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, output_size=1):
        super(SalesLSTM, self).__init__()
        self.hidden_size = hidden_size
        # LSTM Layer: Captures temporal dependencies
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        # Fully Connected Layer: Maps hidden state to output (Revenue)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden state with zeros
        h0 = torch.zeros(1, x.size(0), self.hidden_size) 
        c0 = torch.zeros(1, x.size(0), self.hidden_size)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

model = SalesLSTM()
criterion = nn.MSELoss() # Mean Squared Error (Standard for regression)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 3. TRAIN THE MODEL ---
print("   -> Starting Training Loop...")
for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 5 == 0:
        print(f"      Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}")

# --- 4. SAVE ARTIFACTS ---
# We save the model weights AND the scaler (so we can reverse the 0-1 scaling later)
torch.save(model.state_dict(), MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print(f"✅ MODEL SAVED: {MODEL_PATH}")
print(f"✅ SCALER SAVED: {SCALER_PATH}")
print("   (Ready for Phase 4: Deployment)")