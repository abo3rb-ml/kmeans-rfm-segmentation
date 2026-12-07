import numpy as np
import pandas as pd
import time
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load scaled data and raw data
X = np.load('data/processed/rfm_scaled.npy')
rfm_raw = pd.read_csv('data/processed/rfm_raw.csv', index_col=0)

# ==========================================
# Method A: K-Means from Scratch
# ==========================================
def kmeans_from_scratch(X, k, max_iters=100, random_state=42):
    np.random.seed(random_state)
    n_samples, n_features = X.shape
    
    # 1. Initialize centroids randomly from the data points
    random_indices = np.random.choice(n_samples, k, replace=False)
    centroids = X[random_indices]
    
    for i in range(max_iters):
        # 2. Calculate distances from each point to each centroid
        # X is (n, m), centroids is (k, m). We want a matrix of (n, k)
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        
        # 3. Assign each point to the closest centroid
        labels = np.argmin(distances, axis=1)
        
        # 4. Calculate new centroids
        new_centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        
        # Check for convergence (if centroids don't move)
        if np.all(centroids == new_centroids):
            print(f"Converged at iteration {i}")
            break
            
        centroids = new_centroids
        
    return labels, centroids

# Run K-Means from Scratch (Let's try K=4)
K = 4
print(f"--- K-Means (From Scratch) with K={K} ---")
t0 = time.time()
labels_scratch, centroids_scratch = kmeans_from_scratch(X, K)
t1 = time.time()
print(f"Training time: {t1 - t0:.4f} seconds")
print(f"Silhouette Score (Scratch): {silhouette_score(X, labels_scratch):.4f}")

# ==========================================
# Method B: Scikit-Learn K-Means
# ==========================================
print(f"\n--- Scikit-Learn K-Means with K={K} ---")
t0 = time.time()
sk_kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
labels_sk = sk_kmeans.fit_predict(X)
t1 = time.time()
print(f"Training time: {t1 - t0:.4f} seconds")
print(f"Silhouette Score (Sklearn): {silhouette_score(X, labels_sk):.4f}")

# ==========================================
# Business Interpretation
# ==========================================
print("\n--- Business Interpretation ---")
# Add labels to the raw RFM dataframe
rfm_raw['Cluster'] = labels_scratch

# Calculate the mean of each feature per cluster
cluster_summary = rfm_raw.groupby('Cluster').mean()
print("Cluster Averages:")
print(cluster_summary)