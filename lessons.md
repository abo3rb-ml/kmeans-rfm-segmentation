# Lessons Learned - K-Means & RFM

## 💡 Things I Learned

1. **Feature Scaling is Non-Negotiable:** I learned that without `StandardScaler`, K-Means would be entirely dominated by the Monetary feature (which has large numbers), completely ignoring the Frequency and Recency. 
2. **K-Means Algorithm:** I learned how to implement the Euclidean distance matrix in NumPy (`np.linalg.norm`) and iteratively update centroids.
3. **RFM Analysis:** I learned how to transform raw transactional data into behavioral features by grouping by `CustomerID`.
4. **Optimal K:** I learned that the Elbow Method (looking at Inertia) and Silhouette Score are visual and mathematical ways to justify the number of clusters to business stakeholders.
5. **Algorithmic Performance:** I realized that my custom K-Means was actually faster than Scikit-Learn's default because sklearn performs multiple restarts (`n_init=10`) to avoid local minima.

## ❌ A Mistake I Made

**Not setting a random state:** In unsupervised learning, random initialization can lead to different cluster assignments every time. By setting `np.random.seed(42)`, I ensured my results were reproducible.

## 🎤 Potential Interview Questions

**Q1: Why is scaling absolutely necessary in K-Means?**
*   **Answer:** K-Means uses Euclidean distance. If one feature has a much larger scale (like income in thousands) compared to another (like age in tens), the distance will be dominated entirely by the larger feature. Scaling ensures all features contribute equally to the distance calculation.

**Q2: How do you choose the value of K?**
*   **Answer:** Using the Elbow Method (plotting inertia vs K and looking for the elbow point) and Silhouette Analysis (choosing K with the highest silhouette score).
