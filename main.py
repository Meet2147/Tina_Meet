"""
Rolling Stones Spotify Cohort Analysis
======================================

This script performs:
1) Data loading and inspection
2) Cleaning & feature engineering
3) EDA (visuals + insights)
4) PCA dimensionality reduction
5) KMeans clustering with elbow & silhouette
6) Cluster profiling & report generation
"""

# ----------------------------- IMPORTS -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.utils import resample

# ----------------------------- CONFIG -----------------------------
DATA_PATH = Path(r"E:\song_project\rolling_stones_spotify (1).csv")
OUT_DIR = Path(r"E:\song_project\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------- 1) LOAD & INSPECT -----------------------------
df = pd.read_csv(DATA_PATH)
orig_shape = df.shape

df.columns = (
    df.columns.str.strip().str.replace(r"\s+", "_", regex=True).str.lower()
)
print({"original_shape": orig_shape, "columns": list(df.columns)})

# First few rows
head_df = df.head(10)
head_df.to_csv(OUT_DIR / "head_10_rows.csv", index=False)
head_df.to_html(OUT_DIR / "head_10_rows.html", index=False)

# Missing values summary
missing = df.isna().sum().sort_values(ascending=False).to_frame("missing_count")
missing.to_csv(OUT_DIR / "missing_values_summary.csv")

# Duplicate check
id_candidates = [c for c in df.columns if "id" in c.lower()]
id_col = next((c for c in id_candidates if df[c].notna().sum() > 0 and df[c].nunique() > 0), None)
dupe_count = df.duplicated(subset=[id_col]).sum() if id_col else None
pd.DataFrame({"id_column_used": [id_col], "duplicated_by_id": [dupe_count]}).to_csv(
    OUT_DIR / "duplicate_summary.csv", index=False
)

# ----------------------------- 2) DATA CLEANING -----------------------------
drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
df_clean = df.drop(columns=drop_cols)

df_clean["release_date"] = pd.to_datetime(df_clean["release_date"], errors="coerce")
df_clean["year"] = df_clean["release_date"].dt.year
df_clean["duration_min"] = df_clean["duration_ms"] / 60000.0

num_cols = [
    "acousticness","danceability","energy","instrumentalness","liveness",
    "loudness","speechiness","tempo","valence","popularity","duration_ms","duration_min"
]
for c in num_cols:
    if c in df_clean.columns:
        df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")

core_cols = ["id", "name", "album"] + num_cols
df_clean = df_clean.dropna(subset=[c for c in core_cols if c in df_clean.columns]).copy()

if "loudness" in df_clean.columns:
    df_clean = df_clean[(df_clean["loudness"] >= -60) & (df_clean["loudness"] <= 0)]
if "popularity" in df_clean.columns:
    df_clean = df_clean[(df_clean["popularity"] >= 0) & (df_clean["popularity"] <= 100)]
if "duration_ms" in df_clean.columns:
    df_clean = df_clean[(df_clean["duration_ms"] > 5000) & (df_clean["duration_ms"] < 30*60*1000)]

df_clean.to_csv(OUT_DIR / "rolling_stones_spotify_clean.csv", index=False)
print(f"Cleaned dataset saved: {OUT_DIR}/rolling_stones_spotify_clean.csv")

# ----------------------------- 3) EDA -----------------------------
pop_threshold = df_clean["popularity"].quantile(0.75)
album_pop_counts = (
    df_clean.assign(popular_flag=df_clean["popularity"] >= pop_threshold)
            .groupby("album")["popular_flag"].sum()
            .sort_values(ascending=False)
)
album_pop_counts.head(15).plot(kind="bar")
plt.title("Top 15 albums by count of popular tracks (>=75th percentile)")
plt.tight_layout()
plt.savefig(OUT_DIR / "top_albums_popular_count.png")
plt.show()

# Correlation matrix
feature_cols = [c for c in num_cols if c in df_clean.columns and c != "duration_ms"]
corr = df_clean[feature_cols].corr()
plt.figure()
plt.imshow(corr, interpolation='nearest')
plt.title("Correlation Heatmap — Audio Features & Popularity")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.index)), corr.index)
plt.colorbar()
plt.tight_layout()
plt.savefig(OUT_DIR / "correlation_heatmap.png")
plt.show()

# Popularity trend by year
year_trend = (
    df_clean.dropna(subset=["year"])
            .groupby("year")["popularity"]
            .median().reset_index()
)
plt.plot(year_trend["year"], year_trend["popularity"], marker="o")
plt.title("Median Popularity over Years")
plt.xlabel("Year")
plt.ylabel("Median Popularity")
plt.tight_layout()
plt.savefig(OUT_DIR / "median_popularity_by_year.png")
plt.show()

# ----------------------------- 4) PCA -----------------------------
df_clean["loudness_pos"] = -df_clean["loudness"]
model_features = [
    "acousticness","danceability","energy","instrumentalness","liveness",
    "loudness_pos","speechiness","tempo","valence","duration_ms"
]
df_model = df_clean.dropna(subset=model_features).copy()
X_scaled = StandardScaler().fit_transform(df_model[model_features])
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
plt.scatter(X_pca[:,0], X_pca[:,1], s=10)
plt.title("PCA Scatter (2 components) — All Tracks")
plt.tight_layout()
plt.savefig(OUT_DIR / "pca_scatter_all.png")
plt.show()

# ----------------------------- 5) CLUSTERING -----------------------------
k_values = list(range(2, 7))
inertias, sil_scores = [], []
sample_size = min(400, X_pca.shape[0])
X_pca_sample, idx_sample = resample(X_pca, np.arange(X_pca.shape[0]),
                                    n_samples=sample_size, random_state=123, replace=False)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=5)
    labels_full = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca_sample, labels_full[idx_sample]))

best_k = k_values[int(np.argmax(sil_scores))]
print(f"Best k = {best_k}, silhouette = {max(sil_scores):.4f}")

plt.plot(k_values, inertias, marker="o")
plt.title("Elbow (k=2..6)")
plt.tight_layout()
plt.savefig(OUT_DIR / "elbow_inertia.png")
plt.show()

plt.plot(k_values, sil_scores, marker="o")
plt.title("Silhouette (k=2..6)")
plt.tight_layout()
plt.savefig(OUT_DIR / "silhouette_scores.png")
plt.show()

# Final clustering
best_k = 2
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans_final.fit_predict(X_scaled)
df_clusters = df_model.copy()
df_clusters["cluster"] = labels
df_clusters.to_csv(OUT_DIR / "rolling_stones_spotify_clustered.csv", index=False)

plt.figure()
for cl in range(best_k):
    mask = df_clusters["cluster"] == cl
    plt.scatter(X_pca[mask,0], X_pca[mask,1], s=10, label=f"Cluster {cl}")
plt.legend()
plt.title(f"KMeans Clusters (k={best_k}) in PCA Space")
plt.tight_layout()
plt.savefig(OUT_DIR / "pca_kmeans_clusters.png")
plt.show()

# ----------------------------- 6) CLUSTER PROFILING -----------------------------
if "duration_min" not in df_clusters and "duration_ms" in df_clusters:
    df_clusters["duration_min"] = df_clusters["duration_ms"]/60000.0
if "loudness_pos" not in df_clusters and "loudness" in df_clusters:
    df_clusters["loudness_pos"] = -df_clusters["loudness"]

profile_cols = [
    "acousticness","danceability","energy","instrumentalness","liveness",
    "loudness_pos","speechiness","tempo","valence","duration_min","popularity"
]
profile_cols = [c for c in profile_cols if c in df_clusters.columns]
feature_means = df_clusters.groupby("cluster")[profile_cols].mean().round(3)
counts = df_clusters.groupby("cluster").size().to_frame("n_tracks")

plt.figure()
feature_means["popularity"].plot(kind="bar")
plt.title("Average Popularity per Cluster")
plt.tight_layout()
plt.savefig(OUT_DIR / "avg_popularity_per_cluster.png")
plt.show()

# ----------------------------- 7) CLUSTER DESCRIPTORS -----------------------------
Z = (df_clusters[profile_cols] - df_clusters[profile_cols].mean()) / df_clusters[profile_cols].std(ddof=0)
desc = []
for cl in sorted(df_clusters["cluster"].unique()):
    mask = df_clusters["cluster"] == cl
    z_mean = Z[mask].mean().sort_values(ascending=False)
    desc.append({
        "cluster": cl,
        "size": int(mask.sum()),
        "top_high_features": ", ".join(z_mean.head(4).index),
        "top_low_features": ", ".join(z_mean.tail(3).index)
    })
desc_df = pd.DataFrame(desc)

# Save reports
feature_means.to_csv(OUT_DIR / "cluster_feature_means.csv")
counts.to_csv(OUT_DIR / "cluster_sizes.csv")
desc_df.to_csv(OUT_DIR / "spotify_clusters_report.csv", index=False)

with open(OUT_DIR / "spotify_clusters_report.md", "w", encoding="utf-8") as f:
    f.write("# Rolling Stones — Spotify Cohorts Report\n\n")
    f.write(f"## Best k: {best_k}\n\n")
    f.write("### Cluster Sizes\n")
    f.write(counts.to_csv(index=True))
    f.write("\n### Feature Means\n")
    f.write(feature_means.to_csv(index=True))
    f.write("\n### Descriptors\n")
    f.write(desc_df.to_csv(index=False))

print(f"\nAll analysis complete. Reports saved in: {OUT_DIR}")
