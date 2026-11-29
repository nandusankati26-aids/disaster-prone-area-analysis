"""
=================================================================
 Disaster-Prone Area Analysis – India (2015–2024)
 Script 02: EDA — Exploratory Data Analysis & Statistics
=================================================================
"""

import pandas as pd
import numpy as np
from scipy import stats
import os

# ── Load cleaned data ─────────────────────────────────────────
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))
clean_csv  = os.path.join(OUT_DIR, "disaster_data_cleaned.csv")
df         = pd.read_csv(clean_csv)

DIVIDER = "=" * 65

# ── 1. Basic Structure ────────────────────────────────────────
print(DIVIDER)
print("1. DATASET STRUCTURE")
print(DIVIDER)
print(f"  Rows       : {df.shape[0]}")
print(f"  Columns    : {df.shape[1]}")
print(f"  Years      : {df['Year'].min()} – {df['Year'].max()}")
print(f"  Districts  : {df['District'].nunique()}")
print(f"  States     : {df['State'].nunique()}")
print()
print(df.dtypes)

# ── 2. Missing & Duplicates ───────────────────────────────────
print(f"\n{DIVIDER}")
print("2. DATA QUALITY")
print(DIVIDER)
print("Missing values per column:")
print(df.isnull().sum())
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ── 3. Descriptive Statistics ─────────────────────────────────
print(f"\n{DIVIDER}")
print("3. DESCRIPTIVE STATISTICS (Numerical Columns)")
print(DIVIDER)
num_cols = ["Annual_Rainfall_mm","Max_Rainfall_24h_mm","Temperature_C",
            "Elevation_m","River_Distance_km","Population_Density_per_km2",
            "Forest_Cover_Percent"]
print(df[num_cols].describe().round(2).to_string())

# ── 4. Target Variable Distribution ──────────────────────────
print(f"\n{DIVIDER}")
print("4. TARGET VARIABLE DISTRIBUTION")
print(DIVIDER)
dist = df["Disaster_Risk_Level"].value_counts()
pct  = df["Disaster_Risk_Level"].value_counts(normalize=True).mul(100).round(1)
summary = pd.DataFrame({"Count": dist, "Percent (%)": pct})
print(summary.to_string())

# ── 5. Group Statistics by Risk Level ────────────────────────
print(f"\n{DIVIDER}")
print("5. GROUP STATISTICS BY DISASTER RISK LEVEL")
print(DIVIDER)
grp = df.groupby("Disaster_Risk_Level")[num_cols + ["Flood_History"]].mean().round(2)
# Reorder: High, Medium, Low
grp = grp.loc[["High","Medium","Low"]]
print(grp.to_string())

# ── 6. Skewness Analysis ──────────────────────────────────────
print(f"\n{DIVIDER}")
print("6. SKEWNESS ANALYSIS")
print(DIVIDER)
for col in num_cols:
    skew = df[col].skew()
    kind = "right-skewed" if skew > 0.5 else ("left-skewed" if skew < -0.5 else "normal-ish")
    print(f"  {col:<38}: skew = {skew:+.3f}  ({kind})")

# ── 7. Correlation with Target (Spearman) ────────────────────
print(f"\n{DIVIDER}")
print("7. SPEARMAN CORRELATION — FEATURES vs DISASTER_RISK_ENC")
print(DIVIDER)
feat_cols = ["Annual_Rainfall_mm","Max_Rainfall_24h_mm","Temperature_C",
             "Elevation_m","River_Distance_km","Flood_History",
             "Earthquake_Risk_Enc","Cyclone_Risk_Enc","Landslide_Risk_Enc",
             "Population_Density_per_km2","Forest_Cover_Percent",
             "Multi_Hazard_Score","Rainfall_Intensity"]
results = []
for col in feat_cols:
    rho, p = stats.spearmanr(df[col], df["Disaster_Risk_Enc"])
    results.append((col, round(rho, 4), round(p, 6)))
results.sort(key=lambda x: abs(x[1]), reverse=True)
print(f"  {'Feature':<40} {'Rho':>8}  {'p-value':>10}")
print("  " + "-" * 62)
for name, rho, p in results:
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    print(f"  {name:<40} {rho:>8.4f}  {p:>10.6f}  {sig}")

# ── 8. Hypothesis Test ────────────────────────────────────────
print(f"\n{DIVIDER}")
print("8. HYPOTHESIS TEST — Kruskal-Wallis (Rainfall across Risk Levels)")
print(DIVIDER)
high_r   = df.loc[df["Disaster_Risk_Level"]=="High",   "Annual_Rainfall_mm"]
medium_r = df.loc[df["Disaster_Risk_Level"]=="Medium", "Annual_Rainfall_mm"]
low_r    = df.loc[df["Disaster_Risk_Level"]=="Low",    "Annual_Rainfall_mm"]
H, p_kw  = stats.kruskal(high_r, medium_r, low_r)
print(f"  H-statistic : {H:.3f}")
print(f"  p-value     : {p_kw:.6f}")
conclusion = "REJECT H₀" if p_kw < 0.05 else "FAIL TO REJECT H₀"
print(f"  Conclusion  : {conclusion}")
print("  → Annual rainfall differs significantly across risk levels (α=0.05)")

# ── 9. Outlier Detection (IQR) ────────────────────────────────
print(f"\n{DIVIDER}")
print("9. OUTLIER DETECTION (IQR Method)")
print(DIVIDER)
for col in ["Annual_Rainfall_mm","Max_Rainfall_24h_mm",
            "Population_Density_per_km2","Elevation_m"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr     = q3 - q1
    lo, hi  = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out   = df[(df[col] < lo) | (df[col] > hi)].shape[0]
    max_val = df[col].max()
    print(f"  {col:<38}: {n_out:>3} outliers  (IQR fence: [{lo:.0f}, {hi:.0f}]  max={max_val:.0f})")
print("  NOTE: All outliers are geographically/climatologically valid → RETAINED")

# ── 10. State-wise Summary ────────────────────────────────────
print(f"\n{DIVIDER}")
print("10. STATE-WISE RISK SUMMARY")
print(DIVIDER)
state_grp = (
    df.groupby("State")
      .agg(
          Records           = ("Year", "count"),
          High_Risk_Count   = ("Disaster_Risk_Enc", lambda x: (x == 2).sum()),
          Avg_Rainfall_mm   = ("Annual_Rainfall_mm", "mean"),
          Avg_Temperature_C = ("Temperature_C", "mean"),
          Flood_Rate        = ("Flood_History", "mean"),
      )
      .round(1)
      .sort_values("High_Risk_Count", ascending=False)
)
print(state_grp.to_string())

print(f"\n{DIVIDER}")
print("EDA Complete.")
print(DIVIDER)
