"""
=================================================================
 Disaster-Prone Area Analysis – India (2015–2024)
 Script 03: SQL Analysis via SQLite
=================================================================
"""

import sqlite3
import pandas as pd
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(OUT_DIR, "disaster.db")

conn = sqlite3.connect(db_path)

DIVIDER = "=" * 65

def run_query(title, sql):
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)
    result = pd.read_sql_query(sql, conn)
    print(result.to_string(index=False))
    return result

# ── Q1: Overall Summary Stats ─────────────────────────────────
run_query("Q1 — Overall Statistical Summary", """
SELECT
    COUNT(*)                                        AS total_records,
    MIN(Year)                                       AS year_from,
    MAX(Year)                                       AS year_to,
    COUNT(DISTINCT District)                        AS unique_districts,
    COUNT(DISTINCT State)                           AS unique_states,
    ROUND(AVG(Annual_Rainfall_mm), 1)               AS avg_annual_rainfall_mm,
    ROUND(MIN(Annual_Rainfall_mm), 0)               AS min_rainfall,
    ROUND(MAX(Annual_Rainfall_mm), 0)               AS max_rainfall,
    ROUND(AVG(Temperature_C), 2)                    AS avg_temp_c,
    ROUND(AVG(Population_Density_per_km2), 0)       AS avg_pop_density
FROM disaster_data;
""")

# ── Q2: Risk Level Distribution ───────────────────────────────
run_query("Q2 — Risk Level Distribution (CASE + GROUP BY)", """
SELECT
    Disaster_Risk_Level,
    COUNT(*)                                                              AS record_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM disaster_data), 1)   AS pct_share,
    ROUND(AVG(Annual_Rainfall_mm), 0)                                     AS avg_rainfall,
    ROUND(AVG(Max_Rainfall_24h_mm), 0)                                    AS avg_24h_rain,
    ROUND(AVG(Population_Density_per_km2), 0)                             AS avg_pop_density,
    ROUND(AVG(Forest_Cover_Percent), 1)                                   AS avg_forest_pct,
    ROUND(AVG(Flood_History), 2)                                          AS flood_rate
FROM disaster_data
GROUP BY Disaster_Risk_Level
ORDER BY
    CASE Disaster_Risk_Level
        WHEN 'High'   THEN 1
        WHEN 'Medium' THEN 2
        ELSE 3
    END;
""")

# ── Q3: State-wise Aggregation ────────────────────────────────
run_query("Q3 — State-wise Summary (GROUP BY + HAVING)", """
SELECT
    State,
    COUNT(DISTINCT District)                                              AS districts,
    COUNT(*)                                                              AS total_records,
    SUM(CASE WHEN Disaster_Risk_Level = 'High'   THEN 1 ELSE 0 END)     AS high_risk_count,
    SUM(CASE WHEN Disaster_Risk_Level = 'Medium' THEN 1 ELSE 0 END)     AS medium_risk_count,
    SUM(CASE WHEN Disaster_Risk_Level = 'Low'    THEN 1 ELSE 0 END)     AS low_risk_count,
    ROUND(AVG(Annual_Rainfall_mm), 0)                                     AS avg_rainfall_mm,
    MAX(Max_Rainfall_24h_mm)                                              AS max_24h_rain
FROM disaster_data
GROUP BY State
HAVING COUNT(*) >= 10
ORDER BY high_risk_count DESC;
""")

# ── Q4: Top 10 Districts by Avg Rainfall (Window + CTE) ──────
run_query("Q4 — Top 10 Highest Rainfall Districts (CTE + ROW_NUMBER)", """
WITH ranked AS (
    SELECT
        District,
        State,
        ROUND(AVG(Annual_Rainfall_mm), 0)      AS avg_rainfall,
        ROUND(AVG(Max_Rainfall_24h_mm), 0)     AS avg_max_24h,
        Disaster_Risk_Level                    AS risk_level,
        ROUND(AVG(Forest_Cover_Percent), 1)    AS avg_forest_pct,
        ROW_NUMBER() OVER (
            ORDER BY AVG(Annual_Rainfall_mm) DESC
        ) AS rnk
    FROM disaster_data
    GROUP BY District, State, Disaster_Risk_Level
)
SELECT rnk, District, State, avg_rainfall, avg_max_24h, risk_level, avg_forest_pct
FROM ranked
WHERE rnk <= 10;
""")

# ── Q5: Flood History Impact ──────────────────────────────────
run_query("Q5 — Flood History vs Disaster Risk (Subquery)", """
SELECT
    Flood_History,
    COUNT(*)                                                              AS total,
    SUM(CASE WHEN Disaster_Risk_Level = 'High'   THEN 1 ELSE 0 END)     AS high_count,
    SUM(CASE WHEN Disaster_Risk_Level = 'Medium' THEN 1 ELSE 0 END)     AS med_count,
    SUM(CASE WHEN Disaster_Risk_Level = 'Low'    THEN 1 ELSE 0 END)     AS low_count,
    ROUND(
        SUM(CASE WHEN Disaster_Risk_Level = 'High' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 1
    ) AS high_risk_pct
FROM disaster_data
GROUP BY Flood_History;
""")

# ── Q6: Triple-Threat Districts (CTE) ────────────────────────
run_query("Q6 — Triple-Threat Districts (High Risk + Flood + High Cyclone)", """
WITH triple_threat AS (
    SELECT
        District,
        State,
        COUNT(*)                              AS years_recorded,
        ROUND(AVG(Annual_Rainfall_mm), 0)     AS avg_rain_mm,
        ROUND(AVG(Population_Density_per_km2), 0) AS avg_pop_density
    FROM disaster_data
    WHERE Disaster_Risk_Level = 'High'
      AND Flood_History        = 1
      AND Cyclone_Risk         = 'High'
    GROUP BY District, State
)
SELECT * FROM triple_threat
ORDER BY avg_rain_mm DESC;
""")

# ── Q7: Year-over-Year Rainfall Change (Window Function LAG) ──
run_query("Q7 — YoY Rainfall Change per District (LAG Window Function)", """
SELECT
    Year,
    District,
    State,
    Annual_Rainfall_mm,
    LAG(Annual_Rainfall_mm) OVER (
        PARTITION BY District ORDER BY Year
    ) AS prev_year_rain,
    Annual_Rainfall_mm
        - LAG(Annual_Rainfall_mm) OVER (
            PARTITION BY District ORDER BY Year
          ) AS yoy_change_mm
FROM disaster_data
WHERE District IN ('Alappuzha','Wayanad','Mumbai','Kedarnath')
ORDER BY District, Year;
""")

# ── Q8: Yearly National Average Rainfall KPI ─────────────────
run_query("Q8 — National Average Rainfall KPI by Year", """
SELECT
    Year,
    ROUND(AVG(Annual_Rainfall_mm), 0)                                    AS avg_rainfall,
    ROUND(AVG(Max_Rainfall_24h_mm), 0)                                   AS avg_max_24h,
    COUNT(DISTINCT District)                                              AS districts_reporting,
    SUM(CASE WHEN Disaster_Risk_Level = 'High' THEN 1 ELSE 0 END)       AS high_risk_count,
    SUM(CASE WHEN Disaster_Risk_Level = 'Medium' THEN 1 ELSE 0 END)     AS medium_risk_count
FROM disaster_data
GROUP BY Year
ORDER BY Year;
""")

# ── Q9: Districts Ranked by Population × Rainfall Exposure ───
run_query("Q9 — Exposure Index (Pop Density × Avg Rainfall, ranked)", """
SELECT
    District,
    State,
    Disaster_Risk_Level,
    ROUND(AVG(Population_Density_per_km2), 0)   AS avg_pop_density,
    ROUND(AVG(Annual_Rainfall_mm), 0)            AS avg_rainfall,
    ROUND(
        AVG(Population_Density_per_km2) * AVG(Annual_Rainfall_mm) / 1000000.0,
        2
    ) AS exposure_index,
    RANK() OVER (
        ORDER BY AVG(Population_Density_per_km2) * AVG(Annual_Rainfall_mm) DESC
    ) AS exposure_rank
FROM disaster_data
GROUP BY District, State, Disaster_Risk_Level
ORDER BY exposure_rank
LIMIT 15;
""")

conn.close()
print(f"\n{DIVIDER}")
print("  SQL Analysis Complete.")
print(DIVIDER)
