import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

# Load data
X = np.load('data/processed/rfm_scaled.npy')

# 1. Calculate Inertia (for Elbow Method) and Silhouette Scores
inertia = []
silhouette_scores = []
K_range = range(2, 11)

print("Calculating Inertia and Silhouette Scores for K=2 to 10...")
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X, labels))

# 2. Plot Elbow Method
os.makedirs('reports', exist_ok=True)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(K_range, inertia, marker='o', color='blue', linewidth=2)
plt.title('Elbow Method (Inertia)', fontsize=14)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.grid(True, alpha=0.3)

# 3. Plot Silhouette Score
plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, marker='o', color='green', linewidth=2)
plt.title('Silhouette Score', fontsize=14)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/optimal_k.png')
plt.show()

print("Plot saved to reports/optimal_k.png")