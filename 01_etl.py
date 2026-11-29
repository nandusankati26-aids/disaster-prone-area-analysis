"""
=================================================================
 Disaster-Prone Area Analysis – India (2015–2024)
 Script 01: ETL — Extract, Transform, Load
=================================================================
"""

import pandas as pd
import numpy as np
import sqlite3
import os

# ── 1. EXTRACT ────────────────────────────────────────────────
RAW_FILE = r"c:\Users\EPW INDIA\Downloads\disaster_prone_area_analysis_ my prject.xslx.csv"

df_raw = pd.read_csv(RAW_FILE)
print(f"[ETL] Extracted {len(df_raw)} rows, {df_raw.shape[1]} columns.")

# Preserve original — never modify df_raw
df = df_raw.copy()

# ── 2. TRANSFORM ──────────────────────────────────────────────

# 2a. Ordinal encoding  Low=0, Medium=1, High=2
risk_map = {"Low": 0, "Medium": 1, "High": 2}
df["Earthquake_Risk_Enc"]  = df["Earthquake_Risk"].map(risk_map)
df["Cyclone_Risk_Enc"]     = df["Cyclone_Risk"].map(risk_map)
df["Landslide_Risk_Enc"]   = df["Landslide_Risk"].map(risk_map)
df["Disaster_Risk_Enc"]    = df["Disaster_Risk_Level"].map(risk_map)

# 2b. Composite multi-hazard score (0–6)
df["Multi_Hazard_Score"] = (
    df["Earthquake_Risk_Enc"]
    + df["Cyclone_Risk_Enc"]
    + df["Landslide_Risk_Enc"]
)

# 2c. Rainfall concentration ratio
df["Rainfall_Intensity"] = df["Max_Rainfall_24h_mm"] / df["Annual_Rainfall_mm"]

# 2d. Urban district flag (pop density > 5000/km²)
df["High_Density_Flag"] = (df["Population_Density_per_km2"] > 5000).astype(int)

# 2e. River proximity flag (≤5 km)
df["River_Close_Flag"] = (df["River_Distance_km"] <= 5).astype(int)

# 2f. Log-transform elevation
df["Log_Elevation"] = np.log1p(df["Elevation_m"])

print("[ETL] Derived columns added:")
for c in ["Earthquake_Risk_Enc","Cyclone_Risk_Enc","Landslide_Risk_Enc",
          "Disaster_Risk_Enc","Multi_Hazard_Score","Rainfall_Intensity",
          "High_Density_Flag","River_Close_Flag","Log_Elevation"]:
    print(f"       + {c}")

# ── 3. LOAD ───────────────────────────────────────────────────

# 3a. Save cleaned CSV
OUT_DIR   = os.path.dirname(os.path.abspath(__file__))
clean_csv = os.path.join(OUT_DIR, "disaster_data_cleaned.csv")
df.to_csv(clean_csv, index=False)
print(f"[ETL] Cleaned CSV  → {clean_csv}")

# 3b. Load into SQLite for SQL analysis
db_path = os.path.join(OUT_DIR, "disaster.db")
conn = sqlite3.connect(db_path)
df.to_sql("disaster_data", conn, index=False, if_exists="replace")
conn.close()
print(f"[ETL] SQLite DB    → {db_path}")
print(f"[ETL] Complete. Table has {len(df)} rows × {df.shape[1]} columns.")
