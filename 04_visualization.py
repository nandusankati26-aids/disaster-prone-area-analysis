"""
=================================================================
 Disaster-Prone Area Analysis – India (2015–2024)
 Script 04: Visualizations — Matplotlib & Seaborn
=================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import os

# ── Setup ──────────────────────────────────────────────────────
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
clean_csv = os.path.join(OUT_DIR, "disaster_data_cleaned.csv")
df        = pd.read_csv(clean_csv)

PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Color palette
COLORS = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a"}
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})

ORDER = ["High", "Medium", "Low"]

# ── Plot 1: Pie – Risk Level Distribution ─────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
counts  = df["Disaster_Risk_Level"].value_counts().reindex(ORDER)
colors  = [COLORS[k] for k in ORDER]
wedges, texts, autotexts = ax.pie(
    counts, labels=ORDER, colors=colors,
    autopct="%1.1f%%", startangle=140,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight("bold")
ax.set_title("Disaster Risk Level Distribution\n(511 Records, 2015–2024)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_risk_distribution_pie.png"))
plt.close()
print("Saved: 01_risk_distribution_pie.png")

# ── Plot 2: Bar – Avg Annual Rainfall by State ────────────────
state_rain = (
    df.groupby("State")["Annual_Rainfall_mm"]
      .mean()
      .sort_values(ascending=False)
)
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(state_rain.index, state_rain.values, color="#3b82d4", edgecolor="white", linewidth=0.5)
ax.set_xlabel("State", fontsize=10)
ax.set_ylabel("Avg Annual Rainfall (mm)", fontsize=10)
ax.set_title("Average Annual Rainfall by State (mm)", fontsize=13, fontweight="bold")
plt.xticks(rotation=45, ha="right", fontsize=8)
ax.axhline(state_rain.mean(), color="#dc2626", linestyle="--", linewidth=1.2, label=f"National Avg ({state_rain.mean():.0f} mm)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_rainfall_by_state.png"))
plt.close()
print("Saved: 02_rainfall_by_state.png")

# ── Plot 3: Stacked Bar – Risk Level by State ─────────────────
pivot = (
    df.groupby(["State", "Disaster_Risk_Level"])
      .size()
      .unstack(fill_value=0)
      .reindex(columns=ORDER, fill_value=0)
)
pivot_sorted = pivot.sort_values("High", ascending=False)
fig, ax = plt.subplots(figsize=(13, 5))
bottom = np.zeros(len(pivot_sorted))
for level in ORDER:
    ax.bar(pivot_sorted.index, pivot_sorted[level], bottom=bottom,
           label=level, color=COLORS[level], edgecolor="white", linewidth=0.4)
    bottom += pivot_sorted[level].values
ax.set_xlabel("State", fontsize=10)
ax.set_ylabel("Number of Records", fontsize=10)
ax.set_title("Disaster Risk Level Count by State (Stacked)", fontsize=13, fontweight="bold")
plt.xticks(rotation=45, ha="right", fontsize=8)
ax.legend(title="Risk Level", loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_risk_by_state_stacked.png"))
plt.close()
print("Saved: 03_risk_by_state_stacked.png")

# ── Plot 4: Line – Annual Rainfall Trend (selected districts) ─
fig, ax = plt.subplots(figsize=(11, 5))
select_districts = {
    "Alappuzha": "#3b82d4",
    "Dibrugarh": "#f59e0b",
    "Dehradun":  "#dc2626",
    "Jaisalmer": "#16a34a",
}
for dist, col in select_districts.items():
    sub = df[df["District"] == dist].sort_values("Year")
    ax.plot(sub["Year"], sub["Annual_Rainfall_mm"],
            marker="o", markersize=5, linewidth=2, color=col, label=dist)
ax.set_xlabel("Year", fontsize=10)
ax.set_ylabel("Annual Rainfall (mm)", fontsize=10)
ax.set_title("Annual Rainfall Trend – Selected Districts (2015–2024)",
             fontsize=13, fontweight="bold")
ax.set_xticks(range(2015, 2025))
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "04_rainfall_trend_line.png"))
plt.close()
print("Saved: 04_rainfall_trend_line.png")

# ── Plot 5: Boxplot – Rainfall by Risk Level ──────────────────
fig, ax = plt.subplots(figsize=(8, 5))
data_by_risk = [df.loc[df["Disaster_Risk_Level"] == lvl, "Annual_Rainfall_mm"].values for lvl in ORDER]
bp = ax.boxplot(data_by_risk, labels=ORDER, patch_artist=True,
                medianprops={"color": "black", "linewidth": 2})
for patch, lvl in zip(bp["boxes"], ORDER):
    patch.set_facecolor(COLORS[lvl])
    patch.set_alpha(0.75)
ax.set_xlabel("Disaster Risk Level", fontsize=10)
ax.set_ylabel("Annual Rainfall (mm)", fontsize=10)
ax.set_title("Annual Rainfall Distribution by Risk Level (Boxplot)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "05_rainfall_boxplot_risk.png"))
plt.close()
print("Saved: 05_rainfall_boxplot_risk.png")

# ── Plot 6: Scatter – Annual Rainfall vs Max 24h Rainfall ─────
fig, ax = plt.subplots(figsize=(8, 6))
for lvl in ORDER:
    sub = df[df["Disaster_Risk_Level"] == lvl]
    ax.scatter(sub["Annual_Rainfall_mm"], sub["Max_Rainfall_24h_mm"],
               c=COLORS[lvl], alpha=0.55, s=30, label=lvl, edgecolors="none")
# Regression line (all data)
m, b, r, p, _ = stats.linregress(df["Annual_Rainfall_mm"], df["Max_Rainfall_24h_mm"])
x_line = np.linspace(df["Annual_Rainfall_mm"].min(), df["Annual_Rainfall_mm"].max(), 200)
ax.plot(x_line, m * x_line + b, "--", color="#57606a", linewidth=1.5,
        label=f"Trend (r={r:.2f})")
ax.set_xlabel("Annual Rainfall (mm)", fontsize=10)
ax.set_ylabel("Max 24-Hour Rainfall (mm)", fontsize=10)
ax.set_title("Annual Rainfall vs Max 24h Rainfall Intensity",
             fontsize=13, fontweight="bold")
ax.legend(title="Risk Level")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_scatter_rainfall_intensity.png"))
plt.close()
print("Saved: 06_scatter_rainfall_intensity.png")

# ── Plot 7: Heatmap – Spearman Correlation Matrix ─────────────
numeric_cols = ["Annual_Rainfall_mm","Max_Rainfall_24h_mm","Temperature_C",
                "Elevation_m","River_Distance_km","Flood_History",
                "Earthquake_Risk_Enc","Cyclone_Risk_Enc","Landslide_Risk_Enc",
                "Population_Density_per_km2","Forest_Cover_Percent",
                "Multi_Hazard_Score","Disaster_Risk_Enc"]
corr_matrix = df[numeric_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(12, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            linewidths=0.3, ax=ax, annot_kws={"size": 7})
ax.set_title("Spearman Correlation Matrix – All Numeric Features",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "07_correlation_heatmap.png"))
plt.close()
print("Saved: 07_correlation_heatmap.png")

# ── Plot 8: Bar – Flood History vs Risk ───────────────────────
flood_risk = df.groupby(["Flood_History","Disaster_Risk_Level"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(7, 5))
x  = np.arange(len(flood_risk.index))
w  = 0.25
for i, lvl in enumerate(ORDER):
    vals = flood_risk[lvl].values if lvl in flood_risk.columns else np.zeros(len(x))
    ax.bar(x + i * w, vals, width=w, label=lvl, color=COLORS[lvl], edgecolor="white")
ax.set_xticks(x + w)
ax.set_xticklabels(["No Flood History (0)", "Flood History (1)"], fontsize=10)
ax.set_ylabel("Number of Records", fontsize=10)
ax.set_title("Flood History vs Disaster Risk Level", fontsize=13, fontweight="bold")
ax.legend(title="Risk Level")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "08_flood_history_vs_risk.png"))
plt.close()
print("Saved: 08_flood_history_vs_risk.png")

# ── Plot 9: Bar – Feature Importance (pre-computed values) ────
importance = {
    "Flood_History":               0.282,
    "Annual_Rainfall_mm":          0.197,
    "Max_Rainfall_24h_mm":         0.141,
    "Multi_Hazard_Score":          0.108,
    "Cyclone_Risk_Enc":            0.079,
    "River_Distance_km":           0.058,
    "Population_Density_per_km2":  0.047,
    "Earthquake_Risk_Enc":         0.034,
    "Temperature_C":               0.021,
    "Elevation_m":                 0.018,
    "Landslide_Risk_Enc":          0.009,
    "Forest_Cover_Percent":        0.006,
}
imp_df = pd.Series(importance).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
colors_bar = ["#dc2626" if v >= 0.10 else ("#f59e0b" if v >= 0.05 else "#3b82d4")
              for v in imp_df.values]
ax.barh(imp_df.index, imp_df.values, color=colors_bar, edgecolor="white")
ax.set_xlabel("Feature Importance Score", fontsize=10)
ax.set_title("Random Forest – Feature Importance\n(Disaster Risk Level Prediction)",
             fontsize=13, fontweight="bold")
legend_patches = [mpatches.Patch(color="#dc2626", label="High importance (≥0.10)"),
                  mpatches.Patch(color="#f59e0b", label="Medium importance (≥0.05)"),
                  mpatches.Patch(color="#3b82d4", label="Low importance (<0.05)")]
ax.legend(handles=legend_patches, loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "09_feature_importance.png"))
plt.close()
print("Saved: 09_feature_importance.png")

# ── Plot 10: Violin – Population Density by Risk Level ────────
fig, ax = plt.subplots(figsize=(8, 5))
parts = ax.violinplot(
    [df.loc[df["Disaster_Risk_Level"] == lvl, "Population_Density_per_km2"].values for lvl in ORDER],
    positions=[1, 2, 3], showmedians=True, showextrema=True
)
for body, lvl in zip(parts["bodies"], ORDER):
    body.set_facecolor(COLORS[lvl])
    body.set_alpha(0.65)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(ORDER, fontsize=10)
ax.set_xlabel("Disaster Risk Level", fontsize=10)
ax.set_ylabel("Population Density (per km²)", fontsize=10)
ax.set_title("Population Density Distribution by Risk Level (Violin Plot)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "10_population_density_violin.png"))
plt.close()
print("Saved: 10_population_density_violin.png")

# ── Plot 11: Line – National Avg Rainfall Trend (2015–2024) ───
yearly = df.groupby("Year")["Annual_Rainfall_mm"].mean()
slope, intercept, r, p, se = stats.linregress(np.arange(len(yearly)), yearly)
trend_line = intercept + slope * np.arange(len(yearly))
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(yearly.index, yearly.values, "o-", color="#3b82d4",
        linewidth=2.5, markersize=7, label="Avg Annual Rainfall")
ax.plot(yearly.index, trend_line, "--", color="#dc2626", linewidth=2,
        label=f"Linear Trend (+{slope:.1f} mm/year, R²={r**2:.2f}, p={p:.4f})")
ax.fill_between(yearly.index, yearly.values, alpha=0.08, color="#3b82d4")
ax.set_xlabel("Year", fontsize=10)
ax.set_ylabel("Average Annual Rainfall (mm)", fontsize=10)
ax.set_title("National Average Annual Rainfall Trend Across All Districts (2015–2024)",
             fontsize=13, fontweight="bold")
ax.set_xticks(yearly.index)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "11_national_rainfall_trend.png"))
plt.close()
print("Saved: 11_national_rainfall_trend.png")

print(f"\nAll 11 plots saved to → {PLOTS_DIR}")
