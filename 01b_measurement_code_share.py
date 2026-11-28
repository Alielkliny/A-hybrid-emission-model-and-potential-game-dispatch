"""
Stage 01b. Share of generating unit-hours and CO2 mass whose CO2 value the monitors measured directly, from the
CAMPD measurement code of each hour in the 2016-2025 panel (data quality statement for the Methods).
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "processed" / "cohort_hourly_development.parquet"
RES = ROOT / "data" / "processed" / "cohort_hourly_reserved.parquet"
OUT = ROOT / "results" / "ci_si1" / "table_T1f_co2_measurement_codes.csv"


def main():
    con = duckdb.connect()
    con.execute("SET threads TO 3;")
    df = con.execute(f"""
        SELECT COALESCE(co2_mass_measurement_code, 'Not reported') AS measurement_code,
               COUNT(*) AS generating_unit_hours, SUM(target_tonnes_co2) AS co2_tonnes
        FROM read_parquet(['{DEV.as_posix()}', '{RES.as_posix()}'])
        WHERE gross_load_mw > 0
        GROUP BY 1 ORDER BY 2 DESC""").df()
    df["share_unit_hours_pct"] = 100 * df["generating_unit_hours"] / df["generating_unit_hours"].sum()
    df["share_co2_pct"] = 100 * df["co2_tonnes"].fillna(0) / df["co2_tonnes"].fillna(0).sum()
    df.to_csv(OUT, index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
