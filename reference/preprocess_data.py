
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

HISTORY = 24
HORIZON = 6
MAX_GAP_MINUTES = 30
MAX_SPEED_MPS = 30
EARTH_RADIUS = 6_371_000.0

# 1. Load annual GPS files
files = sorted(RAW_DIR.glob("LBBG_ZEEBRUGGE-gps-*.csv"))

if not files:
    raise FileNotFoundError(f"No GPS CSV files found in {RAW_DIR}")

columns = [
    "individual-local-identifier",
    "timestamp",
    "location-lat",
    "location-long",
]

frames = []

for file in files:
    df = pd.read_csv(
        file,
        usecols=columns,
        dtype={"individual-local-identifier": "string"},
        low_memory=False,
    )
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# 2. Standardize columns and types
data = data.rename(
    columns={
        "individual-local-identifier": "animal_id",
        "location-lat": "lat",
        "location-long": "lon",
    }
)

data["animal_id"] = data["animal_id"].astype("string").str.strip()
data["timestamp"] = pd.to_datetime(
    data["timestamp"], utc=True, errors="coerce"
)
data["lat"] = pd.to_numeric(data["lat"], errors="coerce")
data["lon"] = pd.to_numeric(data["lon"], errors="coerce")

# 3. Remove invalid records and exact duplicates
data = data.dropna(
    subset=["animal_id", "timestamp", "lat", "lon"]
)

data = data[
    (data["animal_id"] != "")
    & data["lat"].between(-90, 90)
    & data["lon"].between(-180, 180)
]

data = data.drop_duplicates(
    subset=["animal_id", "timestamp", "lat", "lon"]
)

data = data.sort_values(
    ["animal_id", "timestamp"]
).reset_index(drop=True)

# 4. Compute elapsed time between observations
data["dt_minutes"] = (
    data.groupby("animal_id")["timestamp"]
    .diff()
    .dt.total_seconds()
    / 60
)

# 5. Compute GPS movement speeds
previous_lat = data.groupby("animal_id")["lat"].shift()
previous_lon = data.groupby("animal_id")["lon"].shift()

lat1 = np.radians(previous_lat)
lat2 = np.radians(data["lat"])
dlat = lat2 - lat1
dlon = np.radians(data["lon"] - previous_lon)

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1) * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
).clip(0, 1)

distance_m = 2 * EARTH_RADIUS * np.arcsin(np.sqrt(a))
dt_seconds = data["dt_minutes"] * 60

speed_mps = distance_m / dt_seconds

# Only consider speeds over valid, positive time intervals
bad_speed = (
    (dt_seconds > 0)
    & (dt_seconds <= MAX_GAP_MINUTES * 60)
    & (speed_mps > MAX_SPEED_MPS)
)

print(f"Suspicious transitions: {bad_speed.sum():,}")

# 6. Identify continuous trajectory segments
first_observation = (
    data["animal_id"] != data["animal_id"].shift()
)

new_segment = (
    first_observation
    | (data["dt_minutes"] <= 0)
    | (data["dt_minutes"] > MAX_GAP_MINUTES)
    | bad_speed
)

data["segment_id"] = (
    new_segment.fillna(True)
    .to_numpy(dtype=np.int64)
    .cumsum()
)

# 7. Save cleaned observations
output_path = PROCESSED_DIR / "gps_cleaned.parquet"
data.to_parquet(output_path, index=False)

# 8. Count valid 24 -> 6 windows
segment_sizes = (
    data.groupby(["animal_id", "segment_id"])
    .size()
    .reset_index(name="segment_length")
)

segment_sizes["valid_windows"] = (
    segment_sizes["segment_length"] - HISTORY - HORIZON + 1
).clip(lower=0)

windows_per_animal = (
    segment_sizes.groupby("animal_id")["valid_windows"]
    .sum()
    .reset_index()
)

# Include gulls with zero valid windows
all_animals = pd.DataFrame({
    "animal_id": data["animal_id"].unique()
})

windows_per_animal = all_animals.merge(
    windows_per_animal,
    on="animal_id",
    how="left",
)

windows_per_animal["valid_windows"] = (
    windows_per_animal["valid_windows"]
    .fillna(0)
    .astype("int64")
)

windows_per_animal.to_csv(
    PROCESSED_DIR / "windows_per_animal.csv",
    index=False,
)

# 9. Print summary
print(f"Cleaned observations: {len(data):,}")
print(f"Unique gulls: {data['animal_id'].nunique():,}")
print(f"Continuous segments: {data['segment_id'].nunique():,}")
print(
    f"Valid 24→6 windows: "
    f"{windows_per_animal['valid_windows'].sum():,}"
)
print(
    "Gulls with at least one valid window:",
    (windows_per_animal["valid_windows"] > 0).sum(),
)

print("\nWindows per gull:")
print(windows_per_animal["valid_windows"].describe())

print("\nSampling intervals (minutes):")
print(
    data["dt_minutes"].describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]
    )
)

print(f"\nSaved: {output_path}")
print(f"Saved: {PROCESSED_DIR / 'windows_per_animal.csv'}")
