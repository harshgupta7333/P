import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

iris = load_iris()
X = iris.data[:, :2]     


plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c='gray')
plt.title("Data Before Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X)


labels = kmeans.labels_


centroids = kmeans.cluster_centers_


SSE = kmeans.inertia_
print("SSE:", SSE)

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='X', label='Centroids')
plt.title("Clusters After K-Means")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
