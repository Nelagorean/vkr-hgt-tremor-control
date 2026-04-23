"""
Heterogeneous Graph Transformer (HGT) for EEG motor command classification.

Key architectural decisions:
  - 3 HGT layers with residual connections and LayerNorm
  - 96 hidden channels, 4 attention heads
  - Anatomical area-wise pooling (mean+max per area + global pooling)
    -> preserves spatial localization of motor activity,
       resolves mirror-class confusion (HandClose/HandOpen, Rotate L/R)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv, Linear

from ..features.graph_builder import CHANNEL_TO_AREA, N_AREAS


class HGTModel(nn.Module):
    """
    HGT with area-wise pooling for 5-class EEG classification.

    Metadata:
      node types: 'channel', 'area'
      edge types: (channel, anat,    channel)
                  (channel, func,    channel)
                  (channel, in_area, area)
                  (area,    adj,     area)

    Pooling:
      For each of 5 anatomical areas:            mean + max over channels of this area
      Global pool over all 22 channels:          mean + max
      Pool over 5 area-nodes:                    mean + max
      -> 14 vectors of hidden_channels concatenated into final graph representation
    """

    def __init__(self, in_channels=15, hidden_channels=96, out_channels=5,
                 num_heads=4, num_layers=3, dropout=0.25):
        super().__init__()

        self.metadata = (
            ["channel", "area"],
            [
                ("channel", "anat",    "channel"),
                ("channel", "func",    "channel"),
                ("channel", "in_area", "area"),
                ("area",    "adj",     "area"),
            ],
        )

        # Per-type input projection
        self.lin_dict = nn.ModuleDict({
            "channel": Linear(in_channels, hidden_channels),
            "area":    Linear(in_channels, hidden_channels),
        })

        # Stack of HGT convolutions with residual + LayerNorm
        self.convs = nn.ModuleList([
            HGTConv(hidden_channels, hidden_channels, self.metadata, heads=num_heads)
            for _ in range(num_layers)
        ])
        self.norms_channel = nn.ModuleList([
            nn.LayerNorm(hidden_channels) for _ in range(num_layers)
        ])
        self.norms_area = nn.ModuleList([
            nn.LayerNorm(hidden_channels) for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Register channel indices per area as buffers (move to GPU with model)
        self.n_areas = N_AREAS
        for area_id in range(self.n_areas):
            mask = (CHANNEL_TO_AREA == area_id)
            idx = torch.tensor(np.where(mask)[0], dtype=torch.long)
            self.register_buffer(f"area_channels_{area_id}", idx)

        # Pool dim: 5 areas × (mean + max) + 2 (global ch mean/max) + 2 (area mean/max)
        pool_dim = (2 * self.n_areas + 2 + 2) * hidden_channels  # 14 × hidden

        # Classification head (2-layer MLP)
        self.out_lin = nn.Sequential(
            Linear(pool_dim, hidden_channels * 2),
            nn.ELU(),
            nn.Dropout(dropout),
            Linear(hidden_channels * 2, hidden_channels),
            nn.ELU(),
            nn.Dropout(dropout),
            Linear(hidden_channels, out_channels),
        )

    def forward(self, hetero_data):
        # Initial projection
        x_dict = {k: self.lin_dict[k](v) for k, v in hetero_data.x_dict.items()}

        # HGT layers with residual + LayerNorm
        for i, conv in enumerate(self.convs):
            x_new = conv(x_dict, hetero_data.edge_index_dict)
            x_dict = {
                "channel": self.dropout(F.elu(self.norms_channel[i](
                    x_new["channel"] + x_dict["channel"]
                ))),
                "area":    self.dropout(F.elu(self.norms_area[i](
                    x_new["area"] + x_dict["area"]
                ))),
            }

        # Area-wise pooling + global pooling
        ch_emb = x_dict["channel"]   # [22, hidden]
        ar_emb = x_dict["area"]      # [5,  hidden]

        parts = []
        # Per-area mean+max
        for area_id in range(self.n_areas):
            idx = getattr(self, f"area_channels_{area_id}")
            area_ch = ch_emb[idx]
            parts.append(area_ch.mean(dim=0))
            parts.append(area_ch.max(dim=0).values)

        # Global mean+max over channels
        parts.append(ch_emb.mean(dim=0))
        parts.append(ch_emb.max(dim=0).values)

        # Mean+max over area nodes
        parts.append(ar_emb.mean(dim=0))
        parts.append(ar_emb.max(dim=0).values)

        graph_repr = torch.cat(parts, dim=0).unsqueeze(0)
        return self.out_lin(graph_repr)
