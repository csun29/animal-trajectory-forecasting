
from pathlib import Path
import numpy as np
import pandas as pd

HISTORY = 24
HORIZON = 6
EARTH_RADIUS = 6_371_000.0


def make_window(segment, start):
    """
    Construct one 24 -> 6 forecasting example.

    X: (24, 3) historical east/north displacements and time offsets
    T_future: (6,) future time offsets in hours
    Y: (6, 2) future east/north displacements in meters
    """
    window = segment.iloc[start:start + HISTORY + HORIZON]

    lat = np.deg2rad(window["lat"].to_numpy(dtype=np.float64))
    lon = np.deg2rad(window["lon"].to_numpy(dtype=np.float64))

    # Use the final historical observation as the spatial origin
    lat0 = lat[HISTORY - 1]
    lon0 = lon[HISTORY - 1]

    east = EARTH_RADIUS * (lon - lon0) * np.cos(lat0)
    north = EARTH_RADIUS * (lat - lat0)

    timestamps = window["timestamp"].to_numpy(
        dtype="datetime64[ns]"
    )

    # Time relative to the final historical observation
    hours = (
        (timestamps - timestamps[HISTORY - 1])
        / np.timedelta64(1, "h")
    ).astype(np.float64)

    X = np.column_stack([
        east[:HISTORY],
        north[:HISTORY],
        hours[:HISTORY]
    ]).astype(np.float32)

    T_future = hours[HISTORY:].astype(np.float32)

    Y = np.column_stack([
        east[HISTORY:],
        north[HISTORY:]
    ]).astype(np.float32)

    return X, T_future, Y


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent

    data = pd.read_parquet(
        ROOT / "data" / "processed" / "gps_cleaned.parquet"
    )

    # Select one segment with at least 30 observations
    segment_sizes = data.groupby("segment_id").size()
    valid_id = segment_sizes[
        segment_sizes >= HISTORY + HORIZON
    ].index[0]

    segment = data[data["segment_id"] == valid_id]

    X, T_future, Y = make_window(segment, start=0)

    print("X shape:", X.shape)
    print("T_future shape:", T_future.shape)
    print("Y shape:", Y.shape)

    print("\nLast historical position:", X[-1, :2])
    print("Last historical time:", X[-1, 2])

    print("\nFuture time offsets (hours):")
    print(T_future)

    print("\nFuture displacement targets (meters):")
    print(Y)

    assert X.shape == (24, 3)
    assert T_future.shape == (6,)
    assert Y.shape == (6, 2)

    assert np.allclose(X[-1], 0)
    assert np.all(T_future > 0)

    print("\nWindow generation passed.")
