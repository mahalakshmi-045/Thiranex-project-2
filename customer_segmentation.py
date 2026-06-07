import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans

# -------------------------
# STEP 1: Load dataset
# -------------------------
df = pd.read_csv("Mall_Customers.csv")

# Basic checks
print(df.head())
print(df.info())
print(df.describe())

# -------------------------
# STEP 2: Feature Selection
# -------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# -------------------------
# STEP 3: Elbow Method
# -------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# -------------------------
# STEP 4: Apply K-Means
# -------------------------
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# -------------------------
# STEP 5: Cluster Visualization
# -------------------------
plt.figure(figsize=(8,5))
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=df['Cluster'], cmap='rainbow')

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation")
plt.show()

# -------------------------
# STEP 6: Cluster Analysis (IMPORTANT)
# -------------------------
print("\nCluster Mean Values:")
print(df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean())