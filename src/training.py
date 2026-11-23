"""Shared PyTorch training loop with early stopping on validation ROC-AUC."""
import copy
import time

import numpy as np
import torch
from torch import nn

from src.metrics import compute_metrics


@torch.no_grad()
def predict(model, loader, device):
    """Return (labels, probabilities of AI) for every batch in `loader`."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_model(model, train_loader, val_loader, device, lr, weight_decay, epochs, patience, augment=None):
    """Train with Adam and binary cross-entropy. Keeps the weights from the epoch with
    the best validation ROC-AUC. Returns (best model, history list, seconds taken)."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best_auc, best_state, bad_epochs = [], -1.0, None, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            if augment is not None:
                x = augment(x)
            x, y = x.to(device), y.float().to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)

        y_val, p_val = predict(model, val_loader, device)
        p_clip = np.clip(p_val, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y_val * np.log(p_clip) + (1 - y_val) * np.log(1 - p_clip)))
        m = compute_metrics(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
                        "val_acc": m["accuracy"], "val_auc": m["roc_auc"]})
        print(f"epoch {epoch:3d}  train_loss {total / n:.4f}  val_loss {val_loss:.4f}  "
              f"val_acc {m['accuracy']:.3f}  val_auc {m['roc_auc']:.3f}")

        if m["roc_auc"] > best_auc:
            best_auc, best_state, bad_epochs = m["roc_auc"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping: no val ROC-AUC improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    return model, history, time.time() - start


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
