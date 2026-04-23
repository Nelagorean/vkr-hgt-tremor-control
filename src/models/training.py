"""
Training, evaluation, save and load functions for HGT and Deep MLP models.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==================== HGT training ====================

def train_gnn_model(model, train_graphs, train_labels,
                    epochs=200, lr=0.002, weight_decay=1e-4,
                    label_smoothing=0.1, val_fraction=0.15,
                    random_state=42, save_path=None):
    """
    Train HGT model with:
      - AdamW optimizer + CosineAnnealingLR scheduler
      - Cross-entropy with label smoothing
      - Gradient clipping (max_norm=1.0)
      - Internal val split, best checkpoint saved by val accuracy

    Parameters
    ----------
    save_path : str or None
        If given, saves best model weights to this path after training.
        Creates parent directories if needed.

    Returns list of average training losses per epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Internal train/val split for monitoring
    idx_tr, idx_val = train_test_split(
        range(len(train_graphs)), test_size=val_fraction,
        random_state=random_state, stratify=train_labels,
    )
    graphs_tr = [train_graphs[i] for i in idx_tr]
    labels_tr = [train_labels[i] for i in idx_tr]
    graphs_val = [train_graphs[i] for i in idx_val]
    labels_val = [train_labels[i] for i in idx_val]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    train_losses = []
    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        # Shuffle each epoch
        perm = np.random.permutation(len(graphs_tr))
        for p in perm:
            graph = graphs_tr[p].to(device)
            label = torch.tensor([labels_tr[p]], dtype=torch.long).to(device)
            optimizer.zero_grad()
            loss = criterion(model(graph), label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(graphs_tr)
        train_losses.append(avg_loss)

        # Validation every 10 epochs + best checkpoint
        if (epoch + 1) % 10 == 0:
            model.eval()
            correct = 0
            with torch.no_grad():
                for g, lbl in zip(graphs_val, labels_val):
                    g = g.to(device)
                    pred = model(g).argmax(dim=1).item()
                    if pred == lbl:
                        correct += 1
            val_acc = correct / len(graphs_val)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                marker = " <- best"
            else:
                marker = ""

            current_lr = scheduler.get_last_lr()[0]
            print(f"    Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}, LR: {current_lr:.5f}{marker}")

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"    [OK] Restored weights with best Val Acc = {best_val_acc:.4f}")

    # Save checkpoint to disk if requested
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "best_val_acc": best_val_acc,
            "hyperparameters": {
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "val_fraction": val_fraction,
            },
        }, save_path)
        print(f"    [OK] Model saved to {save_path}")

    return train_losses


def load_hgt_model(model, checkpoint_path):
    """
    Load HGT model weights from a saved checkpoint.

    Parameters
    ----------
    model : HGTModel
        An instantiated HGT model (with the same architecture as when saved).
    checkpoint_path : str
        Path to the .pt file saved by train_gnn_model.

    Returns
    -------
    model : HGTModel
        The same model with weights loaded. Also moved to the available device.
    checkpoint : dict
        Full checkpoint dictionary (contains 'best_val_acc', 'hyperparameters').
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    best_acc = checkpoint.get("best_val_acc", "unknown")
    print(f"[OK] Loaded HGT checkpoint from {checkpoint_path}")
    print(f"     Best validation accuracy at save time: {best_acc}")
    return model, checkpoint


def evaluate_gnn_model(model, test_graphs, test_labels):
    """Evaluate HGT on test set. Returns predictions and class probabilities."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    predictions, probabilities = [], []

    with torch.no_grad():
        for graph, _ in zip(test_graphs, test_labels):
            graph = graph.to(device)
            out = model(graph)
            probs = F.softmax(out, dim=1).cpu().numpy()
            predictions.append(out.argmax(dim=1).item())
            probabilities.append(probs[0])

    return np.array(predictions), np.array(probabilities)


# ==================== Deep MLP training ====================

def train_deep_mlp(model, X_train, y_train, X_val, y_val,
                   epochs=200, lr=0.002, batch_size=32):
    """
    Train Deep MLP with AdamW + CosineAnnealingLR.
    Returns trained model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        if (epoch + 1) % 30 == 0:
            model.eval()
            with torch.no_grad():
                preds = model(X_val_t.to(device)).argmax(dim=1).cpu().numpy()
                val_acc = accuracy_score(y_val, preds)
            print(f"    Epoch {epoch+1}/{epochs}, "
                  f"Loss: {total_loss/len(dataloader):.4f}, Val Acc: {val_acc:.4f}")
    return model
