import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
import numpy as np

url = "https://raw.githubusercontent.com/aishwaryamate/Datasets/main/Mall_Customers.csv"
df = pd.read_csv(url)


print(df.head())
print(df.info())
print(df.isnull().sum())

# Scale features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X = StandardScaler().fit_transform(X)

# Elbow method
inertia = []
for i in range(1, 11):
    m = KMeans(n_clusters=i, random_state=42, n_init=10).fit(X)
    inertia.append(m.inertia_)

plt.plot(range(1, 11), inertia, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# K-Means clustering
k = 5
km = KMeans(n_clusters=k, random_state=42, n_init=10)
kl = km.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=kl, cmap='viridis')
plt.scatter(*km.cluster_centers_.T, c='red', marker='X', s=200, label='Centroids')
plt.xlabel("Standardized Annual Income")
plt.ylabel("Standardized Spending Score")
plt.title("K-Means Clustering")
plt.legend()
plt.show()

# Hierarchical clustering
hc = AgglomerativeClustering(n_clusters=k, linkage='ward')
hl = hc.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=hl, cmap='viridis')
plt.xlabel("Standardized Annual Income")
plt.ylabel("Standardized Spending Score")
plt.title("Agglomerative Hierarchical Clustering")
plt.show()

# Dendrogram
dendrogram(linkage(X, method='ward'))
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Linkage Distance")
plt.show()

# Evaluation
def inertia(X, labels):
    return sum(((X[labels == i] - X[labels == i].mean(axis=0))**2).sum()
               for i in np.unique(labels))

print(pd.DataFrame({
    "Algorithm": ["K-Means", "Agglomerative"],
    "Inertia": [km.inertia_, inertia(X, hl)],
    "Silhouette Score": [
        silhouette_score(X, kl),
        silhouette_score(X, hl)
    ]
}))
