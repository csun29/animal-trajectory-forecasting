
import json
from pathlib import Path

import torch
import torch.nn as nn


class PopulationGRU(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()

        self.encoder = nn.GRU(
            input_size=3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, X, T_future):
        # X: (batch, 24, 3)
        # T_future: (batch, 6)

        _, hidden = self.encoder(X)

        # Final hidden state of the last GRU layer
        h = hidden[-1]  # (batch, hidden_size)

        # Repeat the representation for each future time
        horizon = T_future.shape[1]
        h = h.unsqueeze(1).expand(-1, horizon, -1)

        # Append the requested future time
        features = torch.cat(
            [h, T_future.unsqueeze(-1)],
            dim=-1,
        )

        # Predict east/north displacement at each future time
        return self.head(features)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent

    with open(root / "data" / "processed" / "scaling.json") as f:
        scales = json.load(f)

    spatial_scale = scales["spatial_scale"]
    temporal_scale = scales["temporal_scale"]

    model = PopulationGRU()

    # Test with a synthetic mini-batch
    X = torch.randn(64, 24, 3)
    T_future = torch.rand(64, 6)

    Y_pred = model(X, T_future)

    print("========== M0 MODEL TEST ==========")
    print("X:", X.shape)
    print("T_future:", T_future.shape)
    print("Y_pred:", Y_pred.shape)

    print(
        "\nTrainable parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    print("\nScaling constants:")
    print("Spatial:", spatial_scale)
    print("Temporal:", temporal_scale)

    assert Y_pred.shape == (64, 6, 2)
    print("\nM0 forward pass passed.")
