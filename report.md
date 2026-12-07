# Customer Segmentation using K-Means & RFM

This project segments e-commerce customers into distinct groups based on their purchasing behavior (Recency, Frequency, Monetary) using K-Means clustering implemented from scratch.

## 📊 Optimal K Selection
![Optimal K](reports/optimal_k.png)
**Means:** Both the Elbow Method and Silhouette Score suggest that K=4 is the most logical number of clusters. The Elbow plot shows a distinct bend at K=4, and the Silhouette score is maximized or stabilized there.

## 👥 Customer Personas (K=4)

Based on the cluster averages, we can classify the customers into 4 actionable groups:

1. **The VIPs (Cluster 3):** High Frequency, High Monetary, Low Recency. 
   *Action:* Reward them with exclusive loyalty programs to keep them happy.
2. **The Loyal/Regulars (Cluster 1):** Moderate Frequency, Good Monetary, Low Recency. 
   *Action:* Upsell them to become VIPs by offering bundles or premium products.
3. **The New/Promising (Cluster 2):** Low Frequency, Low Monetary, Low Recency. 
   *Action:* Send a welcome series with a small discount to encourage a second purchase.
4. **The Churned/Lost (Cluster 0):** High Recency (haven't bought in a long time), Low Frequency, Low Monetary. 
   *Action:* Send a "We miss you" win-back email with a high-value coupon, or stop spending marketing budget on them.
