"""
02_build_pakistan.py
Builds the Pakistan forest fire dataset (Margalla Hills & Murree/Ayubia belt)
by combining NASA FIRMS VIIRS hotspots (2012-2026) with historical weather from
the free Open-Meteo ERA5 archive API.

Outputs:
  data/pakistan_full.csv        (all valid fire & non-fire days, imbalanced)
  data/pakistan_balanced.csv    (1:3 month-matched fire:non-fire sample for reference)
  plots/monthly_fire_hotspots.png
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOT_DIR = BASE_DIR / "plots"
PLOT_DIR.mkdir(exist_ok=True)

AREAS = {
    "Margalla": ["fire_archive_SV-C2_854255.csv", "fire_nrt_SV-C2_854255.csv"],
    "Murree_Ayubia": ["fire_archive_SV-C2_854256.csv"],
}


def load_area_fires(files):
    dfs = []
    for fname in files:
        p = DATA_DIR / fname
        if p.exists():
            d = pd.read_csv(p)
            d["_source"] = fname
            dfs.append(d)
    f = pd.concat(dfs, ignore_index=True)

    # Identify static non-fire heat sources (type == 2) from archive
    static_pts = f[f["type"] == 2][["latitude", "longitude"]].dropna() if "type" in f.columns else pd.DataFrame()

    # Keep only vegetation fires (type == 0) or NRT rows (type is NaN)
    if "type" in f.columns:
        f = f[f["type"].isna() | (f["type"] == 0)].copy()

    # Exclude NRT hotspots sitting on top of known static type=2 industrial sources (~500m)
    if len(static_pts) > 0 and "type" in f.columns:
        nrt_mask = f["type"].isna()
        if nrt_mask.any():
            slat = static_pts["latitude"].to_numpy()
            slon = static_pts["longitude"].to_numpy()
            keep_nrt = []
            for _, row in f[nrt_mask].iterrows():
                dist = np.hypot(slat - row["latitude"], slon - row["longitude"]).min()
                keep_nrt.append(dist > 0.005)
            drop_idx = f[nrt_mask].index[~np.array(keep_nrt)]
            if len(drop_idx) > 0:
                print(f"  Dropped {len(drop_idx)} NRT rows matching static type=2 source coordinates")
                f = f.drop(index=drop_idx)

    # Exclude low-confidence detections
    if "confidence" in f.columns:
        f = f[f["confidence"].astype(str).str.lower() != "l"].copy()

    f["acq_date"] = pd.to_datetime(f["acq_date"])
    return f


def fetch_open_meteo(lat, lon, start_date, end_date):
    """Fetch ERA5 historical weather in multi-year chunks to avoid huge single requests."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    years = range(int(start_date[:4]), int(end_date[:4]) + 1)
    chunks = []
    # 5-year chunks
    year_list = list(years)
    for i in range(0, len(year_list), 5):
        y0 = year_list[i]
        y1 = year_list[min(i + 4, len(year_list) - 1)]
        s = start_date if y0 == year_list[0] else f"{y0}-01-01"
        e = end_date if y1 == year_list[-1] else f"{y1}-12-31"
        params = {
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "start_date": s,
            "end_date": e,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            "daily": "precipitation_sum",
            "timezone": "Asia/Karachi",
        }
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        j = r.json()

        h = pd.DataFrame(j["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        # Use 12:00 noon local time (same convention as the Algerian Forest Fires dataset)
        noon = h[h["time"].dt.hour == 12].copy()
        noon["date"] = noon["time"].dt.date

        d = pd.DataFrame(j["daily"])
        d["date"] = pd.to_datetime(d["time"]).dt.date

        merged = noon.merge(d[["date", "precipitation_sum"]], on="date", how="inner")
        chunks.append(merged)
        time.sleep(0.4)

    m = pd.concat(chunks, ignore_index=True)
    m = m.rename(columns={
        "temperature_2m": "Temperature",
        "relative_humidity_2m": "RH",
        "wind_speed_10m": "Ws",
        "precipitation_sum": "Rain",
    })
    return m[["date", "Temperature", "RH", "Ws", "Rain"]].dropna()


def main():
    all_areas = []
    monthly_counts = {}

    for area_name, files in AREAS.items():
        print(f"\nProcessing {area_name}...")
        fires = load_area_fires(files)
        lat, lon = fires["latitude"].mean(), fires["longitude"].mean()
        fire_days = set(fires["acq_date"].dt.date)
        print(f"  Clean hotspots: {len(fires)}, unique fire days: {len(fire_days)}")
        print(f"  Centroid: ({lat:.4f}, {lon:.4f}), span: {fires['acq_date'].min().date()} to {fires['acq_date'].max().date()}")

        monthly_counts[area_name] = fires["acq_date"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)

        print("  Downloading Open-Meteo ERA5 weather (2012-2026)...")
        weather = fetch_open_meteo(lat, lon, "2012-01-20", "2026-12-20")
        weather["y"] = weather["date"].isin(fire_days).astype(int)

        # Exclude ambiguous buffer days within +/-3 days of a fire from the negative class
        near_fire = {fd + pd.Timedelta(days=k) for fd in fire_days for k in range(-3, 4) if k != 0}
        weather = weather[(weather["y"] == 1) | (~weather["date"].isin(near_fire))].copy()
        weather["area"] = area_name
        weather["date"] = pd.to_datetime(weather["date"])
        weather["year"] = weather["date"].dt.year
        weather["month"] = weather["date"].dt.month
        weather["dry_season"] = weather["month"].isin([4, 5, 6]).astype(int)
        all_areas.append(weather)

    pk = pd.concat(all_areas, ignore_index=True)
    full_path = DATA_DIR / "pakistan_full.csv"
    pk.to_csv(full_path, index=False)
    print(f"\nSaved {full_path} ({len(pk)} rows)")
    print(pk.groupby(["area", "y"]).size().unstack(fill_value=0))

    # Build a 1:3 balanced reference set (random non-fire days from same area)
    rng = np.random.default_rng(42)
    bal_parts = []
    for area_name, grp in pk.groupby("area"):
        pos = grp[grp["y"] == 1]
        neg = grp[grp["y"] == 0]
        n_neg = min(len(neg), 3 * len(pos))
        neg_sample = neg.sample(n=n_neg, random_state=42)
        bal_parts.append(pd.concat([pos, neg_sample], ignore_index=True))
    pk_bal = pd.concat(bal_parts, ignore_index=True).sort_values(["area", "date"])
    bal_path = DATA_DIR / "pakistan_balanced.csv"
    pk_bal.to_csv(bal_path, index=False)
    print(f"Saved {bal_path} ({len(pk_bal)} rows)")

    # Plot monthly hotspot distribution (evidence for April-June dry-season mode)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(12)
    w = 0.38
    m1 = monthly_counts["Margalla"].to_numpy()
    m2 = monthly_counts["Murree_Ayubia"].to_numpy()
    ax.bar(x - w / 2, m1, w, label="Margalla Hills", color="#d95f02")
    ax.bar(x + w / 2, m2, w, label="Murree / Ayubia belt", color="#7570b3")
    ax.axvspan(2.5, 5.5, color="#fee08b", alpha=0.35, label="Dry-season mode (Apr-Jun)")
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_ylabel("VIIRS Vegetation Fire Hotspots (2012-2026)")
    ax.set_title("Monthly Forest Fire Hotspots: Margalla Hills & Murree/Ayubia Belt")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "monthly_fire_hotspots.png", dpi=180)
    plt.close()
    print(f"Saved {PLOT_DIR / 'monthly_fire_hotspots.png'}")


if __name__ == "__main__":
    main()
