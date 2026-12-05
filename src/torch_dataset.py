
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from window_dataset import HISTORY, HORIZON, make_window


class GPSWindowDataset(Dataset):
    def __init__(self, split="train"):
        root = Path(__file__).resolve().parent.parent
        processed = root / "data" / "processed"

        data = pd.read_parquet(
            processed / "gps_cleaned.parquet"
        )

        splits = pd.read_csv(
            processed / "animal_splits.csv",
            dtype={"animal_id": "string"}
        )

        animal_ids = set(
            splits.loc[
                splits["split"] == split, "animal_id"
            ]
        )

        data = data[
            data["animal_id"].isin(animal_ids)
        ].copy()

        # Store each valid continuous segment once
        self.segments = []
        self.window_counts = []

        for _, segment in data.groupby("segment_id", sort=False):
            n_windows = len(segment) - HISTORY - HORIZON + 1

            if n_windows > 0:
                self.segments.append(
                    segment.reset_index(drop=True)
                )
                self.window_counts.append(n_windows)

        # Map global indices to their corresponding segments
        self.cumulative_counts = np.cumsum(
            self.window_counts
        )

    def __len__(self):
        if len(self.cumulative_counts) == 0:
            return 0

        return int(self.cumulative_counts[-1])

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        segment_idx = np.searchsorted(
            self.cumulative_counts,
            index,
            side="right"
        )

        previous_count = (
            0 if segment_idx == 0
            else self.cumulative_counts[segment_idx - 1]
        )

        start = int(index - previous_count)

        X, T_future, Y = make_window(
            self.segments[segment_idx],
            start
        )

        return (
            torch.from_numpy(X),
            torch.from_numpy(T_future),
            torch.from_numpy(Y),
        )


if __name__ == "__main__":
    # 1. Load training dataset
    dataset = GPSWindowDataset(split="train")

    print(f"Training windows: {len(dataset):,}")

    # 2. Test an individual window
    X, T_future, Y = dataset[0]

    print("\nIndividual window shapes:")
    print("X:", X.shape, X.dtype)
    print("T_future:", T_future.shape, T_future.dtype)
    print("Y:", Y.shape, Y.dtype)

    assert X.shape == (24, 3)
    assert T_future.shape == (6,)
    assert Y.shape == (6, 2)

    print("\nIndividual window test passed.")

    # 3. Create a mini-batch DataLoader
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )

    # 4. Retrieve one mini-batch
    X_batch, T_batch, Y_batch = next(iter(loader))

    print("\nMini-batch shapes:")
    print("X_batch:", X_batch.shape)
    print("T_batch:", T_batch.shape)
    print("Y_batch:", Y_batch.shape)

    assert X_batch.shape == (64, 24, 3)
    assert T_batch.shape == (64, 6)
    assert Y_batch.shape == (64, 6, 2)

    print("\nMini-batch loading passed.")
