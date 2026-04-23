"""
Heterogeneous graph construction for EEG classification.

Graph structure:
  Nodes:
    - 'channel': 22 EEG channels (10-20 system)
    - 'area':     5 anatomical cortical regions
  Edges:
    - (channel, anat,     channel): anatomical k-NN (fixed)
    - (channel, func,     channel): functional connectivity via top-k correlation (dynamic)
    - (channel, in_area,  area):    channel belongs to area (fixed)
    - (area,    adj,      area):    adjacent anatomical regions (fixed)
"""

import numpy as np
import torch
from torch_geometric.data import HeteroData


# ========== Anatomical constants ==========

# 22-channel EEG electrode coordinates (10-20 system, unit hemisphere)
# x: left-right (-1..+1), y: posterior-anterior (-1..+1)
CHANNEL_COORDS = np.array([
    [-0.31,  0.95],  # 0:  Fp1 — frontal
    [ 0.31,  0.95],  # 1:  Fp2 — frontal
    [-0.55,  0.67],  # 2:  F3  — frontal
    [ 0.00,  0.72],  # 3:  Fz  — frontal
    [ 0.55,  0.67],  # 4:  F4  — frontal
    [-0.50,  0.35],  # 5:  FC3 — fronto-central
    [-0.25,  0.38],  # 6:  FC1 — fronto-central
    [ 0.00,  0.40],  # 7:  FCz — fronto-central
    [ 0.25,  0.38],  # 8:  FC2 — fronto-central
    [ 0.50,  0.35],  # 9:  FC4 — fronto-central
    [-0.70,  0.00],  # 10: C3  — central
    [ 0.00,  0.00],  # 11: Cz  — central
    [ 0.70,  0.00],  # 12: C4  — central
    [-0.50, -0.35],  # 13: CP3 — centro-parietal
    [-0.25, -0.38],  # 14: CP1 — centro-parietal
    [ 0.00, -0.40],  # 15: CPz — centro-parietal
    [ 0.25, -0.38],  # 16: CP2 — centro-parietal
    [ 0.50, -0.35],  # 17: CP4 — centro-parietal
    [-0.55, -0.67],  # 18: P3  — parieto-occipital
    [ 0.00, -0.72],  # 19: Pz  — parieto-occipital
    [ 0.55, -0.67],  # 20: P4  — parieto-occipital
    [ 0.00, -0.95],  # 21: Oz  — parieto-occipital
], dtype=np.float32)

# Area assignment: 0=Frontal, 1=Fronto-Central, 2=Central, 3=Centro-Parietal, 4=Parieto-Occipital
CHANNEL_TO_AREA = np.array([
    0, 0, 0, 0, 0,       # Fp1, Fp2, F3, Fz, F4
    1, 1, 1, 1, 1,       # FC3, FC1, FCz, FC2, FC4
    2, 2, 2,             # C3, Cz, C4
    3, 3, 3, 3, 3,       # CP3, CP1, CPz, CP2, CP4
    4, 4, 4, 4,          # P3, Pz, P4, Oz
], dtype=np.int64)

N_AREAS = 5

# Area adjacency on cortical surface
AREA_ADJACENCY = [
    (0, 1), (1, 0),  # Frontal ↔ Fronto-Central
    (1, 2), (2, 1),  # Fronto-Central ↔ Central
    (2, 3), (3, 2),  # Central ↔ Centro-Parietal
    (3, 4), (4, 3),  # Centro-Parietal ↔ Parieto-Occipital
]


def _build_anatomical_knn_edges(coords, k=5):
    """
    Build k-NN graph based on anatomical coordinates.
    Edge weight: Gaussian of distance.
    Returns fixed structure identical for all epochs and subjects.
    """
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    sigma = np.median(dist[dist > 0])

    edge_src, edge_dst, edge_w = [], [], []
    for i in range(n):
        neighbor_idx = np.argsort(dist[i])[1:k + 1]
        for j in neighbor_idx:
            w = float(np.exp(-(dist[i, j] ** 2) / (2 * sigma ** 2)))
            edge_src.append(i); edge_dst.append(int(j)); edge_w.append(w)
            # Symmetric edge for undirected graph
            edge_src.append(int(j)); edge_dst.append(i); edge_w.append(w)

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_weight = torch.tensor(edge_w, dtype=torch.float)
    return edge_index, edge_weight


# Precompute static parts of the graph (don't depend on epoch)
ANAT_EDGE_INDEX, ANAT_EDGE_WEIGHT = _build_anatomical_knn_edges(CHANNEL_COORDS, k=5)

CH_TO_AREA_EDGE_INDEX = torch.tensor(
    [list(range(len(CHANNEL_TO_AREA))), CHANNEL_TO_AREA.tolist()],
    dtype=torch.long,
)
AREA_EDGE_INDEX = torch.tensor(
    [[s for s, _ in AREA_ADJACENCY], [d for _, d in AREA_ADJACENCY]],
    dtype=torch.long,
)


def build_heterogeneous_graph(node_features, class_id,
                              corr_threshold=0.5, k_func=4, scaler=None):
    """
    Build heterogeneous graph from channel feature matrix.

    Parameters
    ----------
    node_features : np.ndarray, shape (n_channels, n_features)
        Channel-wise feature matrix (output of extract_node_features)
    class_id : int
        Ground-truth class label
    corr_threshold : float
        Minimum absolute correlation for functional edge
    k_func : int
        Top-k correlated neighbors per channel
    scaler : sklearn StandardScaler or None
        Pre-fitted scaler for feature normalization

    Returns
    -------
    HeteroData object with 2 node types and 4 edge types
    """
    hetero_data = HeteroData()

    # Normalize features (prevents gradient issues for HGT)
    if scaler is not None:
        node_features_norm = scaler.transform(node_features).astype(np.float32)
    else:
        node_features_norm = node_features

    # Channel nodes
    hetero_data["channel"].x = torch.tensor(node_features_norm, dtype=torch.float)

    # Area nodes: features = mean of channels in each area
    n_features = node_features_norm.shape[1]
    area_features = np.zeros((N_AREAS, n_features), dtype=np.float32)
    for area_id in range(N_AREAS):
        mask = CHANNEL_TO_AREA == area_id
        if mask.any():
            area_features[area_id] = node_features_norm[mask].mean(axis=0)
    hetero_data["area"].x = torch.tensor(area_features, dtype=torch.float)

    # Edge 1: anatomical k-NN (fixed, same for all epochs)
    hetero_data["channel", "anat", "channel"].edge_index = ANAT_EDGE_INDEX.clone()
    hetero_data["channel", "anat", "channel"].edge_weight = ANAT_EDGE_WEIGHT.clone()

    # Edge 2: functional connectivity (dynamic, top-k correlations)
    # Correlation computed on original (unnormalized) features for physiological validity
    n_nodes = len(node_features)
    corr_matrix = np.corrcoef(node_features)
    np.fill_diagonal(corr_matrix, 0.0)

    func_src, func_dst, func_w = [], [], []
    for i in range(n_nodes):
        abs_corr = np.abs(corr_matrix[i])
        top_idx = np.argsort(abs_corr)[-k_func:]
        for j in top_idx:
            if abs_corr[j] < corr_threshold:
                continue
            func_src.append(i); func_dst.append(int(j))
            func_w.append(float(corr_matrix[i, j]))

    if not func_src:
        # Fallback: avoid empty edge index
        func_edge_index = ANAT_EDGE_INDEX.clone()
        func_edge_weight = ANAT_EDGE_WEIGHT.clone() * 0.1
    else:
        func_edge_index = torch.tensor([func_src, func_dst], dtype=torch.long)
        func_edge_weight = torch.tensor(func_w, dtype=torch.float)

    hetero_data["channel", "func", "channel"].edge_index = func_edge_index
    hetero_data["channel", "func", "channel"].edge_weight = func_edge_weight

    # Edge 3: channel → area
    hetero_data["channel", "in_area", "area"].edge_index = CH_TO_AREA_EDGE_INDEX.clone()

    # Edge 4: area ↔ area
    hetero_data["area", "adj", "area"].edge_index = AREA_EDGE_INDEX.clone()

    # Label
    hetero_data["channel"].y = torch.tensor([class_id], dtype=torch.long)

    return hetero_data
