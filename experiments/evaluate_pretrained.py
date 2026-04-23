"""
Load pretrained HGT model and evaluate it on a fresh test set.

Use this instead of full_pipeline.py if you already have trained weights
(e.g. downloaded from Colab) and just want to reproduce the evaluation
without retraining (which takes ~35 minutes on GPU).

Usage:
    python experiments/evaluate_pretrained.py
"""

import os
import sys
import warnings

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.signal_generator import PhysioNetSignalGenerator
from src.features.extraction import extract_node_features
from src.features.graph_builder import build_heterogeneous_graph
from src.models.hgt import HGTModel
from src.models.training import load_hgt_model, evaluate_gnn_model

warnings.filterwarnings("ignore")

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "results", "models", "hgt_best.pt"
)

CLASS_NAMES = ["Hand Close", "Hand Open", "Rotate Right", "Rotate Left", "Rest"]


def main():
    # 1. Regenerate dataset with the SAME random seed as training
    #    (otherwise test split will be different and evaluation meaningless)
    print("[1/4] Regenerating dataset (with same seed for reproducibility)...")
    generator = PhysioNetSignalGenerator(
        sampling_rate=160, duration=2.0, n_channels=22,
        n_subjects=25, random_seed=42,
    )
    X_epochs, y, _, _ = generator.generate_dataset(
        samples_per_class=60, tremor_probability=0.5
    )

    # 2. Rebuild graphs (same pipeline as in full_pipeline.py)
    print("\n[2/4] Rebuilding heterogeneous graphs...")
    all_node_features = [extract_node_features(e, sampling_rate=160) for e in X_epochs]

    train_idx, test_idx = train_test_split(
        range(len(X_epochs)), test_size=0.2, random_state=42, stratify=y,
    )

    train_nodes_stack = np.vstack([all_node_features[i] for i in train_idx])
    node_scaler = StandardScaler().fit(train_nodes_stack)

    test_graphs, test_labels = [], []
    for i in test_idx:
        graph = build_heterogeneous_graph(
            all_node_features[i], y[i],
            corr_threshold=0.5, k_func=4, scaler=node_scaler,
        )
        test_graphs.append(graph)
        test_labels.append(y[i])

    print(f"    Test set: {len(test_graphs)} graphs")

    # 3. Load model
    print("\n[3/4] Loading pretrained HGT model...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"\n[ERROR] Checkpoint not found at {CHECKPOINT_PATH}")
        print("        Train the model first with: python experiments/full_pipeline.py")
        print("        Or place a pretrained hgt_best.pt in results/models/")
        sys.exit(1)

    model = HGTModel(
        in_channels=15, hidden_channels=96, out_channels=5,
        num_heads=4, num_layers=3, dropout=0.25,
    )
    model, checkpoint = load_hgt_model(model, CHECKPOINT_PATH)

    # 4. Evaluate
    print("\n[4/4] Evaluating on test set...")
    preds, probas = evaluate_gnn_model(model, test_graphs, test_labels)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds, average="weighted")

    print(f"\n    Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"    F1-score: {f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(test_labels, preds)
    print(f"\n    Confusion matrix:")
    print(f"    {'':14} " + " ".join(f"{name[:5]:>5}" for name in CLASS_NAMES))
    for i, row in enumerate(cm):
        print(f"    {CLASS_NAMES[i]:14} " + " ".join(f"{v:>5}" for v in row))


if __name__ == "__main__":
    main()
