import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns

# Load dataset
data = pd.read_csv("Pokemon.csv")

# Clean and prepare data
stats = data[['Name', 'Type 1', 'HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']].dropna()
stats = stats.rename(columns={'Type 1': 'Type1', 'Sp. Atk': 'Sp_Atk', 'Sp. Def': 'Sp_Def'})

# Scale features
X = stats[['HP', 'Attack', 'Defense', 'Sp_Atk', 'Sp_Def', 'Speed']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
sse = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    sse.append(km.inertia_)
    print(f"k={k}: SSE={km.inertia_:.2f}")

plt.plot(range(2, 10), sse, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('SSE (inertia)')
plt.title('Elbow Method for Optimal k')
plt.show()

# Clustering
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
stats['cluster'] = kmeans.fit_predict(X_scaled)

# Cluster summary
cluster_summary = stats.groupby('cluster')[['HP', 'Attack', 'Defense', 'Sp_Atk', 'Sp_Def', 'Speed']].mean().round(1)
print("\nAverage stats per cluster:\n", cluster_summary)

# Example Pokémon per cluster
for c in range(k):
    examples = stats[stats['cluster'] == c].head(5)['Name'].tolist()
    print(f"\nCluster {c}: {examples}")

# Count per cluster
print("\nPokémon count per cluster:\n", stats['cluster'].value_counts().sort_index())

# Visualization
sns.scatterplot(x=stats['Attack'], y=stats['Defense'], hue=stats['cluster'], palette='tab10')
plt.title('Pokémon Clusters Based on Base Stats')
plt.xlabel('Attack')
plt.ylabel('Defense')
plt.legend(title='Cluster')
plt.show()

# Save output
stats.to_csv('pokemon_base_stat_clusters.csv', index=False)
print("\nSaved clustered dataset as pokemon_base_stat_clusters.csv")
