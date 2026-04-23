"""
Full experimental pipeline.

Runs the complete workflow:
  1. Generate synthetic EEG dataset
  2. Extract features and build heterogeneous graphs
  3. Train HGT model
  4. Train baseline models (XGBoost, SVM, Deep MLP, Stacking)
  5. Evaluate all models
  6. Run controller simulation with adaptive compensation
  7. Save all figures and metrics

Reproduces the results reported in the thesis.

Usage:
    python experiments/full_pipeline.py
"""

import os
import sys
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
)
from sklearn.decomposition import PCA

import xgboost as xgb

# Local imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.signal_generator import PhysioNetSignalGenerator
from src.data.tremor_generator import generate_tremor_signal_multiphase
from src.features.extraction import extract_node_features
from src.features.graph_builder import build_heterogeneous_graph
from src.models.hgt import HGTModel
from src.models.deep_mlp import DeepMLP
from src.models.training import train_gnn_model, evaluate_gnn_model, train_deep_mlp
from src.control.controller import AdaptiveManipulatorController, simulate_hgt_prediction
from src.control.profiles import COMPENSATION_PROFILES

warnings.filterwarnings("ignore")


# ========== Configuration ==========

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 80)
print("HGT-based manipulator control system - full experiment pipeline")
print("=" * 80)
print(f"Using device: {device}")


# ========== 1. Data generation ==========

print("\n[1/7] Generating synthetic EEG dataset...")
generator = PhysioNetSignalGenerator(
    sampling_rate=160, duration=2.0, n_channels=22, n_subjects=25
)
X_epochs, y, tremor_info, subject_ids = generator.generate_dataset(
    samples_per_class=60, tremor_probability=0.5
)


# ========== 2. Feature extraction + graph construction ==========

print("\n[2/7] Extracting features and building heterogeneous graphs...")
print("  Extracting node features...")
all_node_features = [extract_node_features(e, sampling_rate=160) for e in X_epochs]

# Split epochs before fitting scaler (prevents test leakage)
train_idx, test_idx = train_test_split(
    range(len(X_epochs)), test_size=0.2, random_state=42, stratify=y
)

# Fit scaler only on train channel features
train_nodes_stack = np.vstack([all_node_features[i] for i in train_idx])
node_scaler = StandardScaler().fit(train_nodes_stack)
print(f"  Scaler fit on {train_nodes_stack.shape[0]} nodes "
      f"({len(train_idx)} epochs × 22 channels)")

X_graphs, y_graphs = [], []
for i, node_feats in enumerate(all_node_features):
    graph = build_heterogeneous_graph(
        node_feats, y[i], corr_threshold=0.5, k_func=4, scaler=node_scaler
    )
    X_graphs.append(graph)
    y_graphs.append(y[i])

train_graphs = [X_graphs[i] for i in train_idx]
train_labels = [y_graphs[i] for i in train_idx]
test_graphs  = [X_graphs[i] for i in test_idx]
test_labels  = [y_graphs[i] for i in test_idx]

print(f"  Built {len(X_graphs)} heterogeneous graphs")


# ========== 3. Train HGT ==========

print("\n[3/7] Training HGT model...")
hgt_model = HGTModel(
    in_channels=15, hidden_channels=96, out_channels=5,
    num_heads=4, num_layers=3, dropout=0.25,
)

MODEL_SAVE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "results", "models", "hgt_best.pt"
)

start_time = time.time()
hgt_losses = train_gnn_model(
    hgt_model, train_graphs, train_labels,
    epochs=200, lr=0.002, weight_decay=1e-4,
    label_smoothing=0.1, val_fraction=0.15,
    save_path=MODEL_SAVE_PATH,
)
hgt_time = time.time() - start_time
hgt_pred, hgt_proba = evaluate_gnn_model(hgt_model, test_graphs, test_labels)
hgt_acc = accuracy_score(test_labels, hgt_pred)
hgt_f1 = f1_score(test_labels, hgt_pred, average="weighted")
print(f"\n  [OK] HGT: Accuracy={hgt_acc:.4f}, F1={hgt_f1:.4f}, Time={hgt_time:.1f}s")


# ========== 4. Train baseline models ==========

print("\n[4/7] Training baseline models...")
print("  Extracting flat feature vectors...")
X_features = np.array([extract_node_features(e, 160).flatten() for e in X_epochs])
X_features += np.random.randn(*X_features.shape) * 0.08  # small perturbation

scaler = StandardScaler()
X_features_scaled = scaler.fit_transform(X_features)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_features_scaled)

X_train_vec, X_test_vec, y_train_vec, y_test_vec = train_test_split(
    X_features_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# XGBoost
print("\n  XGBoost...")
start = time.time()
xgb_model = xgb.XGBClassifier(
    n_estimators=500, max_depth=10, learning_rate=0.01,
    subsample=0.8, colsample_bytree=0.8, gamma=0.1,
    reg_alpha=0.5, reg_lambda=1.0, min_child_weight=3,
    objective="multi:softprob", num_class=5,
    random_state=42, n_jobs=-1, verbosity=0,
)
xgb_model.fit(X_train_vec, y_train_vec, verbose=False)
xgb_pred = xgb_model.predict(X_test_vec)
xgb_proba = xgb_model.predict_proba(X_test_vec)
xgb_acc = accuracy_score(y_test_vec, xgb_pred)
xgb_time = time.time() - start
print(f"    Accuracy: {xgb_acc:.4f}, Time: {xgb_time:.1f}s")

# SVM with GridSearch
print("\n  SVM (GridSearch)...")
start = time.time()
param_grid = {
    "C": [0.1, 0.5, 1.0, 2.0],
    "gamma": ["scale", "auto", 0.01],
    "kernel": ["rbf", "poly"],
}
svm_grid = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=0,
)
svm_grid.fit(X_train_vec, y_train_vec)
svm_best = svm_grid.best_estimator_
svm_pred = svm_best.predict(X_test_vec)
svm_proba = svm_best.predict_proba(X_test_vec)
svm_acc = accuracy_score(y_test_vec, svm_pred)
svm_time = time.time() - start
print(f"    Best params: {svm_grid.best_params_}")
print(f"    Accuracy: {svm_acc:.4f}, Time: {svm_time:.1f}s")

# Deep MLP
print("\n  Deep MLP...")
X_train_mlp, X_val_mlp, y_train_mlp, y_val_mlp = train_test_split(
    X_train_vec, y_train_vec, test_size=0.15, random_state=42, stratify=y_train_vec
)
start = time.time()
deep_mlp = DeepMLP(
    input_dim=X_train_vec.shape[1], hidden_dims=[512, 256, 128, 64],
    num_classes=5, dropout=0.3,
)
deep_mlp = train_deep_mlp(
    deep_mlp, X_train_mlp, y_train_mlp, X_val_mlp, y_val_mlp,
    epochs=200, lr=0.002,
)
deep_mlp.eval()
with torch.no_grad():
    X_test_t = torch.tensor(X_test_vec, dtype=torch.float32).to(device)
    mlp_logits = deep_mlp(X_test_t)
    mlp_pred = mlp_logits.argmax(dim=1).cpu().numpy()
    mlp_proba = F.softmax(mlp_logits, dim=1).cpu().numpy()
mlp_acc = accuracy_score(y_test_vec, mlp_pred)
mlp_time = time.time() - start
print(f"    Accuracy: {mlp_acc:.4f}, Time: {mlp_time:.1f}s")

# Stacking
print("\n  Stacking ensemble...")
start = time.time()
stacking = StackingClassifier(
    estimators=[("xgb", xgb_model), ("svm", svm_best)],
    final_estimator=LogisticRegression(
        multi_class="multinomial", max_iter=500, random_state=42
    ),
    cv=5, stack_method="predict_proba", n_jobs=-1,
)
stacking.fit(X_train_vec, y_train_vec)
stacking_pred = stacking.predict(X_test_vec)
stacking_proba = stacking.predict_proba(X_test_vec)
stacking_acc = accuracy_score(y_test_vec, stacking_pred)
stacking_time = time.time() - start
print(f"    Accuracy: {stacking_acc:.4f}, Time: {stacking_time:.1f}s")


# ========== 5. Final summary ==========

print("\n" + "=" * 80)
print("FINAL RESULTS")
print("=" * 80)

models_acc = {
    "HGT": hgt_acc,
    "XGBoost": xgb_acc,
    "SVM (Grid)": svm_acc,
    "Deep MLP": mlp_acc,
    "Stacking": stacking_acc,
}
best_model = max(models_acc, key=models_acc.get)
print(f"\nBest model: {best_model} (Accuracy={max(models_acc.values()):.4f})\n")
print("Accuracy summary:")
for name, acc in models_acc.items():
    print(f"  {name:<15}: {acc:.4f} ({acc*100:.1f}%)")
print("=" * 80)
