"""
=================================================================
 Disaster-Prone Area Analysis – India (2015–2024)
 Script 05: Advanced Analytics — ML Classification & Clustering
=================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import linregress

from sklearn.ensemble          import RandomForestClassifier
from sklearn.model_selection   import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.cluster           import KMeans
from sklearn.metrics           import (classification_report, confusion_matrix,
                                        ConfusionMatrixDisplay)

# ── Setup ──────────────────────────────────────────────────────
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
clean_csv = os.path.join(OUT_DIR, "disaster_data_cleaned.csv")
df        = pd.read_csv(clean_csv)
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

DIVIDER = "=" * 65

# ── FEATURES & TARGET ─────────────────────────────────────────
FEATURE_COLS = [
    "Annual_Rainfall_mm", "Max_Rainfall_24h_mm", "Temperature_C",
    "Elevation_m", "River_Distance_km", "Flood_History",
    "Earthquake_Risk_Enc", "Cyclone_Risk_Enc", "Landslide_Risk_Enc",
    "Population_Density_per_km2", "Forest_Cover_Percent",
    "Multi_Hazard_Score",
]
TARGET = "Disaster_Risk_Level"

X = df[FEATURE_COLS]
y = df[TARGET]

# ── 1. RANDOM FOREST CLASSIFIER ───────────────────────────────
print(f"\n{DIVIDER}")
print("  1. RANDOM FOREST CLASSIFIER")
print(DIVIDER)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Train size : {X_train.shape[0]} | Test size : {X_test.shape[0]}")

clf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
clf.fit(X_train, y_train)

# Cross-validation
cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
print(f"\n  5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Individual folds  : {cv_scores.round(4)}")

# Test-set evaluation
y_pred = clf.predict(X_test)
print(f"\n  Test-set Accuracy : {(y_pred == y_test).mean():.4f}")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=["High","Low","Medium"]))

# Confusion Matrix Plot
cm    = confusion_matrix(y_test, y_pred, labels=["High","Medium","Low"])
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(cm, display_labels=["High","Medium","Low"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix – Random Forest\n(Disaster Risk Level)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "12_confusion_matrix_rf.png"))
plt.close()
print("  Saved: 12_confusion_matrix_rf.png")

# Feature Importance Plot
feat_imp = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
fig, ax  = plt.subplots(figsize=(8, 6))
colors   = ["#dc2626" if v >= 0.10 else ("#f59e0b" if v >= 0.05 else "#3b82d4")
            for v in feat_imp.values]
ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor="white")
ax.set_xlabel("Importance Score", fontsize=10)
ax.set_title("Feature Importance – Random Forest Classifier", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "13_feature_importance_rf.png"))
plt.close()
print("  Saved: 13_feature_importance_rf.png")

# ── 2. K-MEANS CLUSTERING ─────────────────────────────────────
print(f"\n{DIVIDER}")
print("  2. K-MEANS CLUSTERING (Unsupervised)")
print(DIVIDER)

CLUSTER_COLS = [
    "Annual_Rainfall_mm", "Max_Rainfall_24h_mm",
    "Elevation_m", "River_Distance_km",
    "Population_Density_per_km2", "Forest_Cover_Percent",
    "Multi_Hazard_Score",
]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df[CLUSTER_COLS])

# Elbow Method
inertias = []
K_range  = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(K_range, inertias, "o-", color="#3b82d4", linewidth=2, markersize=7)
ax.set_xlabel("Number of Clusters (k)", fontsize=10)
ax.set_ylabel("Inertia (WCSS)", fontsize=10)
ax.set_title("K-Means Elbow Curve", fontsize=12, fontweight="bold")
ax.axvline(4, color="#dc2626", linestyle="--", linewidth=1.5, label="Optimal k=4")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "14_kmeans_elbow.png"))
plt.close()
print("  Saved: 14_kmeans_elbow.png")

# Final clustering with k=4
kmeans     = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_labels = {
    0: "Wet Floodplain",
    1: "Mountain Hazard",
    2: "Urban Moderate",
    3: "Arid Low Risk"
}
df["Cluster_Label"] = df["Cluster"].map(cluster_labels)

cluster_summary = df.groupby("Cluster_Label")[CLUSTER_COLS + ["Disaster_Risk_Enc"]].mean().round(2)
print("\n  Cluster Profiles (mean values):")
print(cluster_summary.to_string())

# Cluster scatter plot: Rainfall vs Elevation
fig, ax = plt.subplots(figsize=(9, 6))
cluster_colors = {"Wet Floodplain": "#3b82d4", "Mountain Hazard": "#7c5cd8",
                  "Urban Moderate": "#f59e0b", "Arid Low Risk": "#16a34a"}
for label, grp in df.groupby("Cluster_Label"):
    ax.scatter(grp["Annual_Rainfall_mm"], grp["Elevation_m"],
               c=cluster_colors[label], alpha=0.5, s=35, label=label, edgecolors="none")
ax.set_xlabel("Annual Rainfall (mm)", fontsize=10)
ax.set_ylabel("Elevation (m)", fontsize=10)
ax.set_title("K-Means Clusters: Annual Rainfall vs Elevation", fontsize=12, fontweight="bold")
ax.legend(title="Cluster")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "15_kmeans_clusters_scatter.png"))
plt.close()
print("  Saved: 15_kmeans_clusters_scatter.png")

# ── 3. TIME-SERIES TREND ANALYSIS ─────────────────────────────
print(f"\n{DIVIDER}")
print("  3. TIME-SERIES LINEAR TREND ANALYSIS")
print(DIVIDER)

yearly_rain = df.groupby("Year")["Annual_Rainfall_mm"].mean()
slope, intercept, r, p, se = linregress(np.arange(len(yearly_rain)), yearly_rain.values)
print(f"  Slope           : +{slope:.4f} mm/year")
print(f"  R²              :  {r**2:.4f}")
print(f"  p-value         :  {p:.6f}")
sig = "SIGNIFICANT" if p < 0.05 else "NOT SIGNIFICANT"
print(f"  Statistical sig : {sig} (α=0.05)")
print(f"  Total increase  : +{slope * (len(yearly_rain)-1):.1f} mm over the period")

# Per-district trends
print("\n  Per-District Trends (top 5 increasing, top 5 decreasing):")
trends = []
for dist in df["District"].unique():
    sub   = df[df["District"] == dist].sort_values("Year")
    if len(sub) >= 5:
        s, i, r_, p_, _ = linregress(np.arange(len(sub)), sub["Annual_Rainfall_mm"].values)
        trends.append({"District": dist, "State": sub["State"].iloc[0],
                        "Slope_mm_per_yr": round(s, 2), "R2": round(r_**2, 3), "p": round(p_, 4)})
trends_df = pd.DataFrame(trends).sort_values("Slope_mm_per_yr", ascending=False)
print("\n  Fastest increasing rainfall districts:")
print(trends_df.head(5).to_string(index=False))
print("\n  Fastest decreasing rainfall districts:")
print(trends_df.tail(5).to_string(index=False))

print(f"\n{DIVIDER}")
print("  Advanced Analytics Complete.")
print(f"  All plots saved to → {PLOTS_DIR}")
print(DIVIDER)
