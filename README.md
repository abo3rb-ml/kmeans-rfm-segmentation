# Customer Segmentation (K-Means from Scratch)

An end-to-end data science project that implements K-Means from scratch using NumPy, and applies it to RFM (Recency, Frequency, Monetary) analysis for customer segmentation.

## 📌 Project Overview
- **Custom K-Means:** Distance calculation, centroid updates, and convergence check.
- **RFM Analysis:** Transforming transactional data into customer-level features.
- **Optimal K:** Using Elbow and Silhouette methods.
- **Business Action:** Translating clusters into marketing personas.

## 📂 Project Structure
- \`src/01_rfm_prep.py\`: Simulates data, calculates RFM, and scales features.
- \`src/02_kmeans.py\`: Custom K-Means implementation and comparison with sklearn.
- \`src/03_optimal_k.py\`: Plots Elbow and Silhouette scores.
- \`reports/\`: Stores the Optimal K plot.

## 🚀 How to Run
1. Install dependencies: \`pip install -r requirements.txt\`
2. Prepare data: \`python src/01_rfm_prep.py\`
3. Run K-Means: \`python src/02_kmeans.py\`
4. Find Optimal K: \`python src/03_optimal_k.py\`
