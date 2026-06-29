"""Model architectures for NEPSE prediction."""
import torch
import torch.nn as nn


class NEPSELSTM(nn.Module):
    """Multi-task LSTM."""
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3, horizons=[1, 5, 10]):
        super().__init__()
        self.horizons = horizons
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.price_heads = nn.ModuleList([nn.Linear(hidden_size, 1) for _ in horizons])
        self.dir_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
            for _ in horizons
        ])

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        prices = [head(last).squeeze(-1) for head in self.price_heads]
        dirs = [head(last).squeeze(-1) for head in self.dir_heads]
        return prices, dirs


class NEPSEMLP(nn.Module):
    """Simple MLP on flattened sequence — much easier to train than LSTM.
    Logistic regression already gets 73% on this data, so a 2-layer MLP should match/beat it.
    """
    def __init__(self, input_size, seq_len=60, hidden_size=256, dropout=0.3, horizons=[1, 5, 10]):
        super().__init__()
        self.horizons = horizons
        flat_size = input_size * seq_len
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.price_heads = nn.ModuleList([nn.Linear(hidden_size // 2, 1) for _ in horizons])
        self.dir_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_size // 2, 1), nn.Sigmoid())
            for _ in horizons
        ])

    def forward(self, x):
        features = self.net(x)
        prices = [head(features).squeeze(-1) for head in self.price_heads]
        dirs = [head(features).squeeze(-1) for head in self.dir_heads]
        return prices, dirs
