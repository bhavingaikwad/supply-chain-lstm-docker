import pandas as pd
import numpy as np
import os
import random

# --- CONFIGURATION ---
NUM_STORES = 20
NUM_PRODUCTS = 50
NUM_TRANSACTIONS = 10000
RAW_DATA_PATH = 'data/raw'

# Ensure directory exists
os.makedirs(RAW_DATA_PATH, exist_ok=True)
np.random.seed(113) # For reproducibility

print("🏭 MANUFACTURING DATA (Day 1 Data Engineering)...")

# --- 1. GENERATE STORES (The Parent Table) ---
# Scenario: Some stores are missing size data (messy).
stores_data = {
    'Store_ID': [f'ST_{i:03d}' for i in range(1, NUM_STORES + 1)],
    'City': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], NUM_STORES),
    'Store_Size_SqFt': [np.random.randint(1500, 8000) if random.random() > 0.1 else np.nan for _ in range(NUM_STORES)],
    'Manager_Name': [f'Manager_{i}' for i in range(NUM_STORES)]
}
df_stores = pd.DataFrame(stores_data)
df_stores.to_csv(f'{RAW_DATA_PATH}/stores.csv', index=False)
print(f"✅ Generated {NUM_STORES} stores -> {RAW_DATA_PATH}/stores.csv")


# --- 2. GENERATE PRODUCTS (The Parent Table) ---
# Scenario: High variance in cost.
categories = ['Electronics', 'Clothing', 'Home & Garden', 'Groceries']
products_data = {
    'Product_ID': [f'PROD_{i:03d}' for i in range(1, NUM_PRODUCTS + 1)],
    'Category': np.random.choice(categories, NUM_PRODUCTS),
    'Unit_Cost': np.round(np.random.uniform(5.0, 300.0, NUM_PRODUCTS), 2),
    'Supplier': [f'Supplier_{chr(65+i%5)}' for i in range(NUM_PRODUCTS)] # Suppliers A, B, C...
}
df_products = pd.DataFrame(products_data)
df_products.to_csv(f'{RAW_DATA_PATH}/products.csv', index=False)
print(f"✅ Generated {NUM_PRODUCTS} products -> {RAW_DATA_PATH}/products.csv")


# --- 3. GENERATE SALES (The Child Table - The "Messy" One) ---
# Scenario: This table records every time an item is scanned.
# Messy Factors: 
#   - 3% of transactions have negative 'Units_Sold' (Returns).
#   - Some dates are strings, some might be formatted differently (we'll simulate cleaner dates here for simplicity but random logic).
print("   ...Simulating 10,000 transactions (this may take a second)...")

# Randomly pick stores and products
txn_stores = np.random.choice(df_stores['Store_ID'], NUM_TRANSACTIONS)
txn_products = np.random.choice(df_products['Product_ID'], NUM_TRANSACTIONS)

# Generate Dates (Past 365 Days)
start_date = pd.to_datetime('2024-01-01')
dates = [start_date + pd.Timedelta(days=np.random.randint(0, 365)) for _ in range(NUM_TRANSACTIONS)]

# Generate Units Sold (Includes Returns!)
units = np.random.randint(1, 10, NUM_TRANSACTIONS)
# Introduce 3% returns (negative values)
for i in range(len(units)):
    if random.random() < 0.03:
        units[i] = units[i] * -1

sales_data = {
    'Transaction_ID': [f'TXN_{i:06d}' for i in range(1, NUM_TRANSACTIONS + 1)],
    'Date': dates,
    'Store_ID': txn_stores,
    'Product_ID': txn_products,
    'Units_Sold': units
}

df_sales = pd.DataFrame(sales_data)

# BUSINESS LOGIC: Calculate Revenue based on Product Cost + 20% Markup
# We merge to get cost, calculate revenue, then drop cost (simulating a register system)
df_sales_merged = df_sales.merge(df_products[['Product_ID', 'Unit_Cost']], on='Product_ID', how='left')
df_sales_merged['Revenue'] = df_sales_merged['Units_Sold'] * (df_sales_merged['Unit_Cost'] * 1.2)
df_sales_final = df_sales_merged.drop(columns=['Unit_Cost'])

df_sales_final.to_csv(f'{RAW_DATA_PATH}/sales.csv', index=False)
print(f"✅ Generated {NUM_TRANSACTIONS} sales records -> {RAW_DATA_PATH}/sales.csv")
print("\n🎉 PHASE 1 COMPLETE: Raw data is ready for ingestion.")