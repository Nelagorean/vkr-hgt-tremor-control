"""
Deep Multi-Layer Perceptron baseline for comparison with HGT.

Architecture: 4 hidden layers (512-256-128-64) with BatchNorm, ReLU, Dropout.
Takes flattened feature vector (22 * 15 = 330) as input.
"""

import torch
import torch.nn as nn


class DeepMLP(nn.Module):
    """Deep fully-connected network for 5-class classification."""

    def __init__(self, input_dim, hidden_dims=(512, 256, 128, 64),
                 num_classes=5, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
