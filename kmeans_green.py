import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

input_csv = "/Users/ece/Desktop/QGIS PROJECT PRESENTATION/green_metrics.csv"
output_csv = "/Users/ece/Desktop/QGIS PROJECT PRESENTATION/green_clusters.csv"

df = pd.read_csv(input_csv)
features = ["area_m2", "perim_m", "nearest_dist_m"]

numeric_df = df[features].apply(pd.to_numeric, errors="coerce")
valid_mask = numeric_df.notna().all(axis=1)

df_clean = df.loc[valid_mask].copy()
X = numeric_df.loc[valid_mask].copy()

print(f"Toplam kayıt: {len(df)} | Analize giren kayıt: {len(X)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

for k in [3, 4, 5]:
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = model.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"k = {k} -> Inertia: {model.inertia_:.2f} | Silhouette Score: {sil:.4f}")

chosen_k = 4
kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=20)
df_clean["cluster"] = kmeans.fit_predict(X_scaled)

print("\n--- KÜME BAZLI KAYIT SAYISI VE ORTALAMALAR ---")
print(df_clean.groupby("cluster")[features].agg(["count", "mean"]))

print("\n--- KÜME BAZLI MEDYAN DEĞERLER ---")
print(df_clean.groupby("cluster")[features].median())

id_cols = [c for c in ["fid", "feat_id", "osm_id", "full_id"] if c in df_clean.columns]
result_df = df_clean[id_cols + features + ["cluster"]].copy()
result_df.to_csv(output_csv, index=False)
print(f"\nÇıktı kaydedildi: {output_csv}")
