import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# 1. Generate a realistic simulated dataset
print("Generating simulated e-commerce data...")
np.random.seed(42)
n_transactions = 10000
n_customers = 1000

# Random dates over 1 year (2023)
dates = pd.date_range(start='2023-01-01', end='2023-12-31', periods=n_transactions)
customer_ids = np.random.randint(1000, 1000 + n_customers, n_transactions)
quantities = np.random.randint(1, 10, n_transactions)
unit_prices = np.random.uniform(10, 100, n_transactions)

df = pd.DataFrame({
    'CustomerID': customer_ids,
    'InvoiceDate': dates,
    'Quantity': quantities,
    'UnitPrice': unit_prices
})

# Calculate Total Spend per transaction
df['TotalSpend'] = df['Quantity'] * df['UnitPrice']

# 2. Calculate RFM
print("Calculating RFM...")
# Use the max date in the dataset as the "snapshot date" to calculate Recency
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
    'CustomerID': 'count', # Frequency (number of transactions)
    'TotalSpend': 'sum' # Monetary
})

# Rename columns
rfm.columns = ['Recency', 'Frequency', 'Monetary']

print(f"RFM dataframe shape: {rfm.shape}")
print("\nFirst 5 customers:")
print(rfm.head())

# 3. Scale the features
# K-Means uses distance, so we MUST scale!
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# Save to processed data
os.makedirs('data/processed', exist_ok=True)
np.save('data/processed/rfm_scaled.npy', rfm_scaled)
# Also save the raw RFM for business interpretation later
rfm.to_csv('data/processed/rfm_raw.csv')

print("\nData preparation complete. Saved to data/processed/")