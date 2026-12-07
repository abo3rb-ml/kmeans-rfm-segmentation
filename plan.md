# Project 5: K-Means from Scratch + RFM Segmentation — Plan

## 1. The Problem
A retail company wants to understand its customer base to run targeted marketing campaigns. We need to segment customers based on their purchasing behavior.

## 2. Required Implementations
- **RFM Analysis:** Calculate Recency, Frequency, and Monetary value for each customer.
- **K-Means from Scratch:** Implement the algorithm using only NumPy (random initialization, distance calculation, centroid updates).
- **Optimal K:** Use the Elbow Method and Silhouette Score to find the best number of clusters.
- **Comparison:** Benchmark against `sklearn.cluster.KMeans`.

## 3. Success Metrics
- Custom K-Means converges and assigns clusters similarly to Scikit-Learn.
- The Elbow and Silhouette plots clearly indicate the optimal number of clusters (K).
- Produce a clear business report describing the personas of each cluster.

## 4. Pre-Data Predictions
- Feature scaling will drastically change the clusters. Without scaling, Monetary value will dominate.
- We will find around 3 to 5 distinct customer segments (e.g., High-value, Low-value, Inactive).
- K-Means from scratch will be slower than sklearn but mathematically identical.

## 5. Data
- **Dataset:** Online Retail Dataset (or a simulated equivalent). We will generate or download a dataset that contains `CustomerID`, `InvoiceDate`, `Quantity`, and `UnitPrice`.