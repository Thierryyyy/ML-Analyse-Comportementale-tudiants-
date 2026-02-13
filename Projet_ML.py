import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

sns.set(style="whitegrid")


df = pd.read_csv("student-por.csv", sep=";")

print("Shape:", df.shape)
print("\nMissing values:")
print(df.isna().sum().sum(), "NA in total")


df = df.drop(columns=["G1", "G2", "G3"], errors="ignore")


X = pd.get_dummies(df, drop_first=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Shape after encoding:", X.shape)


best_k = None
best_sil = -1
silhouette_kmeans = {}

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto")
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    silhouette_kmeans[k] = sil
    print(f"[KMeans] k={k}, silhouette={sil:.3f}")

    if sil > best_sil:
        best_sil = sil
        best_k = k

print(f"\nBest k (KMeans): {best_k} with silhouette = {best_sil:.3f}")

# Fit final KMeans
best_kmeans = KMeans(n_clusters=best_k, random_state=0, n_init="auto")
df['cluster_kmeans'] = best_kmeans.fit_predict(X_scaled)

print("\nKMeans cluster counts:")
print(df['cluster_kmeans'].value_counts())
print("\nCluster means (KMeans):")
print(df.groupby('cluster_kmeans')[['studytime', 'failures', 'absences', 'Dalc', 'Walc']].mean())


# 5) Agglomerative: search for best k

best_k_agg = None
best_sil_agg = -1
silhouette_agg = {}

for k in range(2, 11):
    agg = AgglomerativeClustering(n_clusters=k)
    labels_agg = agg.fit_predict(X_scaled)
    sil_agg = silhouette_score(X_scaled, labels_agg)
    silhouette_agg[k] = sil_agg
    print(f"[Agglo] k={k}, silhouette={sil_agg:.3f}")

    if sil_agg > best_sil_agg:
        best_sil_agg = sil_agg
        best_k_agg = k

print(f"\nBest k (Agglo): {best_k_agg} with silhouette = {best_sil_agg:.3f}")

# Fit final Agglomerative model
agg_best = AgglomerativeClustering(n_clusters=best_k_agg)
df['cluster_agglo'] = agg_best.fit_predict(X_scaled)

print("\nAgglo cluster counts:")
print(df['cluster_agglo'].value_counts())
print("\nCluster means (Agglo):")
print(df.groupby('cluster_agglo')[['studytime', 'failures', 'absences', 'Dalc', 'Walc']].mean())


# 6) DBSCAN: search for best parameters

best_eps = None
best_min_samples = None
best_sil_db = -1

for eps in [0.5, 0.7, 1.0, 1.5]:
    for min_samples in [3, 5, 10]:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels_db = dbscan.fit_predict(X_scaled)

        n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
        if n_clusters < 2:
            continue

        sil_db = silhouette_score(X_scaled, labels_db)
        print(f"[DBSCAN] eps={eps}, min_samples={min_samples}, "
              f"clusters={n_clusters}, silhouette={sil_db:.3f}")

        if sil_db > best_sil_db:
            best_sil_db = sil_db
            best_eps = eps
            best_min_samples = min_samples

if best_eps is not None:
    print(
        f"\nBest DBSCAN params: eps={best_eps}, "
        f"min_samples={best_min_samples}, silhouette={best_sil_db:.3f}"
    )
    dbscan_best = DBSCAN(eps=best_eps, min_samples=best_min_samples)
    df['cluster_dbscan'] = dbscan_best.fit_predict(X_scaled)
    print("\nDBSCAN cluster counts:")
    print(df['cluster_dbscan'].value_counts())
else:
    print("\nDBSCAN did not find suitable parameters")


# PLOT 1: Grouped histograms (EDA)
# PURPOSE:
# - Understand the distribution of each variable BEFORE clustering
# - Detect skewness, outliers and general patterns
# - Fulfills assignment requirement: "Visualizing data distributions"
numeric_cols = ["age", "studytime", "failures", "absences", "Dalc", "Walc"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Distribution of numeric variables (EDA)", fontsize=16)

for i, col in enumerate(numeric_cols):
    ax = axes[i // 3, i % 3]
    ax.hist(df[col], bins=15, edgecolor='black', alpha=0.7)
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# PLOT 2: Silhouette curve
# PURPOSE:
# - Justify the choice of k for KMeans and Agglomerative
# - Shows visually which k gives the best silhouette score
# - Needed to explain hyperparameter tuning in the report
fig, ax = plt.subplots(figsize=(10, 6))
k_values = list(silhouette_kmeans.keys())
ax.plot(k_values, [silhouette_kmeans[k] for k in k_values],
        marker='o', label='KMeans', linewidth=2)
ax.plot(k_values, [silhouette_agg[k] for k in k_values],
        marker='s', label='Agglomerative', linewidth=2)
ax.axvline(best_k, color='blue', linestyle='--', alpha=0.5,
           label=f'Best KMeans k={best_k}')
ax.axvline(best_k_agg, color='orange', linestyle='--', alpha=0.5,
           label=f'Best Agglo k={best_k_agg}')
ax.set_xlabel("Number of clusters (k)", fontsize=12)
ax.set_ylabel("Silhouette score", fontsize=12)
ax.set_title("Silhouette score comparison (KMeans vs Agglomerative)", fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# PLOT 3: Dendrogram (Agglomerative)
# PURPOSE:
# - Visualize the hierarchy of merges in Agglomerative clustering
# - Height of branches = distance between merged clusters
# - Helps motivate using 2 main groups
sample_size = min(100, len(X_scaled))
X_sample = X_scaled[:sample_size]

linkage_matrix = linkage(X_sample, method='ward')
plt.figure(figsize=(12, 6))
dendrogram(linkage_matrix, truncate_mode='lastp', p=12)
plt.title("Dendrogram (Agglomerative - sample of 100 students)", fontsize=14)
plt.xlabel("Cluster index")
plt.ylabel("Merge distance")
plt.tight_layout()
plt.show()

# PLOT 4: KMeans boxplots
# PURPOSE:
# - Interpret KMeans clusters using key variables
# - Show which cluster has higher studytime, failures, absences, etc.
key_vars = ['studytime', 'failures', 'absences']
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Key variables by cluster (KMeans)", fontsize=14)

for i, var in enumerate(key_vars):
    sns.boxplot(data=df, x='cluster_kmeans', y=var, ax=axes[i])
    axes[i].set_title(var)

plt.tight_layout()
plt.show()

# PLOT 5: Agglomerative boxplots
# PURPOSE:
# - Same as PLOT 4 but for Agglomerative clusters
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Key variables by cluster (Agglomerative)", fontsize=14)

for i, var in enumerate(key_vars):
    sns.boxplot(data=df, x='cluster_agglo', y=var, ax=axes[i])
    axes[i].set_title(var)

plt.tight_layout()
plt.show()

# PLOT 6: Correlation heatmap
# PURPOSE:
# - Show relationships between main numeric variables
plt.figure(figsize=(8, 6))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation matrix of numeric variables")
plt.tight_layout()
plt.show()

# PLOT 7: 2D PCA scatter
# PURPOSE:
# - Visualize clusters in 2D space
# - Compare how KMeans and Agglomerative separate the data
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["cluster_kmeans"] = df["cluster_kmeans"]
pca_df["cluster_agglo"] = df["cluster_agglo"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("2D PCA visualization of clusters", fontsize=14)

# KMeans
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="cluster_kmeans",
                palette="Set1", alpha=0.6, ax=axes[0])
axes[0].set_title(f"KMeans (k={best_k}, silhouette={best_sil:.3f})")

# Agglomerative
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="cluster_agglo",
                palette="Set2", alpha=0.6, ax=axes[1])
axes[1].set_title(f"Agglomerative (k={best_k_agg}, silhouette={best_sil_agg:.3f})")

plt.tight_layout()
plt.show()

# PLOT 8 : PCA with DBSCAN
if 'cluster_dbscan' in df.columns:
    pca_df["cluster_dbscan"] = df["cluster_dbscan"]
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="cluster_dbscan",
                    palette="Set3", alpha=0.6)
    plt.title(f"DBSCAN (eps={best_eps}, min_samples={best_min_samples}, "
              f"silhouette={best_sil_db:.3f})")
    plt.tight_layout()
    plt.show()

print("\nVisualizations completed!")
