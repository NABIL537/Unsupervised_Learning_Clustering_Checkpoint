import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import os

# Set style for plots
plt.style.use('default')
sns.set_palette("viridis")

# Load the dataset
df = pd.read_csv('Credit_card_dataset.csv')

# Display basic information about the dataset
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# Check for duplicates
print("\nDuplicate rows:", df.duplicated().sum())

# Check for infinite values
numeric_cols = df.select_dtypes(include=[np.number]).columns
print("\nInfinite values:")
print(np.isinf(df[numeric_cols]).sum())

# Handle missing values (1 missing value in CREDIT_LIMIT)
df = df.dropna()


# Handle outliers using IQR method
def handle_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
    df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
    return df


# Apply outlier treatment to numerical columns
for col in numeric_cols:
    if col != 'CUST_ID':  # Skip the customer ID column
        df = handle_outliers_iqr(df, col)

# Data Visualization - Distribution of numerical features
plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols[1:], 1):  # Skip CUST_ID
    plt.subplot(2, 3, i)
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Correlation matrix
plt.figure(figsize=(10, 8))
correlation_matrix = df[numeric_cols[1:]].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix')
plt.show()

# Prepare data for clustering (using PURCHASES and CREDIT_LIMIT)
X = df[['PURCHASES', 'CREDIT_LIMIT']].copy()

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Hierarchical Clustering using sklearn only (fixed parameter)
hierarchical = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_scaled)

# Plot hierarchical clusters
plt.figure(figsize=(8, 6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=hierarchical_labels, cmap='viridis', s=50, alpha=0.6)
plt.title('Hierarchical Clustering (3 clusters)')
plt.xlabel('Standardized Purchases')
plt.ylabel('Standardized Credit Limit')
plt.colorbar(label='Cluster')
plt.show()

# K-Means Clustering - Find optimal k using elbow method and silhouette score
inertia = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

    if k > 1:  # Silhouette score requires at least 2 clusters
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plot elbow method and silhouette score
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(2, 11), silhouette_scores, 'ro-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score for Different k Values')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Find the best k based on silhouette score
best_k = np.argmax(silhouette_scores) + 2  # +2 because we started from k=2
print(f"Optimal number of clusters (k): {best_k}")

# Perform K-Means with optimal k
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

# Plot K-Means clusters
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', s=50, alpha=0.6)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', marker='X', label='Centroids')
plt.title(f'K-Means Clustering with Optimal k={best_k}')
plt.xlabel('Standardized Purchases')
plt.ylabel('Standardized Credit Limit')
plt.legend()
plt.colorbar(scatter, label='Cluster')
plt.show()

# Add cluster labels to the original dataframe
df_clustered = df.copy()
df_clustered['Cluster'] = kmeans_labels

# Analyze cluster characteristics
cluster_summary = df_clustered.groupby('Cluster')[
    ['PURCHASES', 'CREDIT_LIMIT', 'BALANCE_FREQUENCY', 'PAYMENTS', 'CASH_ADVANCE']].mean()
print("\nCluster Summary:")
print(cluster_summary)

# Visualize cluster characteristics
plt.figure(figsize=(15, 10))
cluster_features = ['PURCHASES', 'CREDIT_LIMIT', 'BALANCE_FREQUENCY', 'PAYMENTS', 'CASH_ADVANCE']

for i, feature in enumerate(cluster_features, 1):
    plt.subplot(2, 3, i)
    sns.barplot(x=cluster_summary.index, y=cluster_summary[feature])
    plt.title(f'Average {feature} by Cluster')
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Create a detailed cluster profile analysis
cluster_profile = df_clustered.groupby('Cluster').agg({
    'PURCHASES': ['mean', 'std', 'count'],
    'CREDIT_LIMIT': ['mean', 'std'],
    'BALANCE_FREQUENCY': ['mean', 'std'],
    'PAYMENTS': ['mean', 'std'],
    'CASH_ADVANCE': ['mean', 'std']
}).round(2)

print("\nDetailed Cluster Profile:")
print(cluster_profile)

# Interpret the clusters
print("\nCluster Interpretation:")
for cluster_id in range(best_k):
    cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
    purchases_mean = cluster_data['PURCHASES'].mean()
    credit_limit_mean = cluster_data['CREDIT_LIMIT'].mean()
    payments_mean = cluster_data['PAYMENTS'].mean()
    cash_advance_mean = cluster_data['CASH_ADVANCE'].mean()
    balance_freq_mean = cluster_data['BALANCE_FREQUENCY'].mean()

    print(f"\nCluster {cluster_id} (Size: {len(cluster_data)} customers):")
    print(f"  - Average Purchases: ${purchases_mean:.2f}")
    print(f"  - Average Credit Limit: ${credit_limit_mean:.2f}")
    print(f"  - Average Payments: ${payments_mean:.2f}")
    print(f"  - Average Cash Advance: ${cash_advance_mean:.2f}")
    print(f"  - Average Balance Frequency: {balance_freq_mean:.2f}")

    # Determine cluster characteristics
    cluster_type = []
    if purchases_mean > df_clustered['PURCHASES'].mean():
        cluster_type.append("High purchase")
    else:
        cluster_type.append("Low purchase")

    if credit_limit_mean > df_clustered['CREDIT_LIMIT'].mean():
        cluster_type.append("High credit limit")
    else:
        cluster_type.append("Low credit limit")

    if cash_advance_mean > df_clustered['CASH_ADVANCE'].mean():
        cluster_type.append("High cash advance")

    print(f"  - Profile: {' '.join(cluster_type)} customers")

# Create a pairplot to visualize relationships between variables by cluster
sample_df = df_clustered.sample(min(500, len(df_clustered)), random_state=42)  # Sample for better visualization
sns.pairplot(sample_df, vars=['PURCHASES', 'CREDIT_LIMIT', 'PAYMENTS', 'CASH_ADVANCE'],
             hue='Cluster', palette='viridis', diag_kind='kde')
plt.suptitle('Pairplot of Variables by Cluster', y=1.02)
plt.show()

print("\nAnalysis completed successfully!")