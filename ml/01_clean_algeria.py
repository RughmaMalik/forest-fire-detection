"""
01_clean_algeria.py
Cleans Algerian_forest_fires_dataset_UPDATE.csv into algeria_clean.csv.
Keeps only the 4 weather features our IoT node + Open-Meteo can obtain:
Temperature (C), RH (%), Ws (km/h), Rain (mm), plus binary label y (1=fire, 0=not fire).
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_PATH = DATA_DIR / "Algerian_forest_fires_dataset_UPDATE.csv"
OUT_PATH = DATA_DIR / "algeria_clean.csv"


def main():
    raw_lines = RAW_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    region = None
    for line in raw_lines:
        if "Region" in line:
            region = "Bejaia" if "Bejaia" in line else "SidiBelAbbes"
            continue
        stripped = line.strip(" ,")
        if not stripped or stripped.startswith("day"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 14:
            continue
        rows.append(parts[:14] + [region])

    cols = [
        "day", "month", "year",
        "Temperature", "RH", "Ws", "Rain",
        "FFMC", "DMC", "DC", "ISI", "BUI", "FWI",
        "Classes", "region",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["Classes"] = df["Classes"].str.strip().str.lower()
    df = df[df["Classes"].isin(["fire", "not fire"])].copy()

    for col in ["day", "month", "year", "Temperature", "RH", "Ws", "Rain"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Temperature", "RH", "Ws", "Rain"]).copy()
    df["y"] = (df["Classes"] == "fire").astype(int)

    keep = ["day", "month", "year", "region", "Temperature", "RH", "Ws", "Rain", "y"]
    df[keep].to_csv(OUT_PATH, index=False)

    print(f"Saved {OUT_PATH} ({len(df)} rows)")
    print(df.groupby(["region", "y"]).size().unstack(fill_value=0))
    print("\nFeature summary:")
    print(df[["Temperature", "RH", "Ws", "Rain"]].describe().round(2))


if __name__ == "__main__":
    main()
