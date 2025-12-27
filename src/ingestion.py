import pandas as pd
import sqlite3
import os

# --- CONFIGURATION ---
RAW_PATH = 'data/raw'
PROCESSED_PATH = 'data/processed'
DB_NAME = 'supply_chain.db' # Temporary in-memory DB

print("🏗️ STARTING ETL PIPELINE (Extract, Transform, Load)...")

# --- 1. EXTRACT (Load CSVs) ---
# We load the raw CSVs into a Pandas DataFrame first
df_stores = pd.read_csv(f'{RAW_PATH}/stores.csv')
df_products = pd.read_csv(f'{RAW_PATH}/products.csv')
df_sales = pd.read_csv(f'{RAW_PATH}/sales.csv')

print(f"   -> Extracted: {len(df_sales)} sales records.")

# --- 2. LOAD TO SQL (Staging) ---
# We dump these into a temporary SQLite database so we can use SQL
conn = sqlite3.connect(DB_NAME)
df_stores.to_sql('stores', conn, if_exists='replace', index=False)
df_products.to_sql('products', conn, if_exists='replace', index=False)
df_sales.to_sql('sales', conn, if_exists='replace', index=False)

# --- 3. TRANSFORM (The "Beast" Logic) ---
# This is the "Employee" part. We use SQL to clean and join.

query = """
SELECT 
    s.Transaction_ID,
    s.Date,
    s.Store_ID,
    st.City,
    st.Manager_Name,
    
    -- IMPUTATION: If Store_Size is NULL, replace with the Average Store Size (approx 4500)
    COALESCE(st.Store_Size_SqFt, 4500) AS Store_Size_SqFt,
    
    s.Product_ID,
    p.Category,
    p.Supplier,
    
    -- CLEANING: We only want positive sales for forecasting (Filtering Returns)
    s.Units_Sold,
    s.Revenue

FROM sales s
LEFT JOIN stores st ON s.Store_ID = st.Store_ID
LEFT JOIN products p ON s.Product_ID = p.Product_ID

WHERE 
    s.Units_Sold > 0  -- Filter out the "Returns" (Negative numbers)
    AND
    p.Category IS NOT NULL -- Safety check
"""

# Execute the query
df_master = pd.read_sql(query, conn)
conn.close()

# Remove the temporary DB file to keep folder clean
if os.path.exists(DB_NAME):
    os.remove(DB_NAME)

print(f"   -> Transformed: {len(df_master)} clean records remaining.")

# --- 4. LOAD (Save to Processed) ---
os.makedirs(PROCESSED_PATH, exist_ok=True)
output_file = f'{PROCESSED_PATH}/master_table.csv'
df_master.to_csv(output_file, index=False)

print(f"✅ SUCCESS: Master dataset saved to {output_file}")
print("   (Ready for Phase 3: Analysis & Modeling)")