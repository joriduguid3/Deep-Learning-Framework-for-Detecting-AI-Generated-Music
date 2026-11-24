"""Plotting helpers shared by the notebooks. Each returns the matplotlib figure."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def plot_history(history, title):
    """Train/val loss and val ROC-AUC per epoch."""
    epochs = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5))
    a.plot(epochs, [h["train_loss"] for h in history], label="train")
    a.plot(epochs, [h["val_loss"] for h in history], label="val")
    a.set(xlabel="epoch", ylabel="BCE loss", title=f"{title}: loss")
    a.legend()
    b.plot(epochs, [h["val_auc"] for h in history], color="tab:green")
    b.set(xlabel="epoch", ylabel="ROC-AUC", title=f"{title}: val ROC-AUC")
    fig.tight_layout()
    return fig


def plot_mel_examples(mels, labels, n=3, title="Log-mel spectrograms"):
    """Show n human (top row) and n AI (bottom row) spectrograms."""
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 5), sharex=True, sharey=True)
    for row, lab in enumerate([0, 1]):
        idx = np.where(labels == lab)[0][:n]
        for col, i in enumerate(idx):
            axes[row, col].imshow(mels[i].astype(np.float32), origin="lower", aspect="auto", cmap="magma")
            axes[row, col].set_title(("human" if lab == 0 else "AI") + f" #{i}")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_confusion_and_roc(y_true, y_prob, title):
    """Confusion matrix at threshold 0.5 and the ROC curve."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, (y_prob >= 0.5).astype(int),
                                            display_labels=["human", "AI"], ax=a, colorbar=False)
    a.set_title(f"{title}: confusion matrix")
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=b)
    b.set_title(f"{title}: ROC curve")
    fig.tight_layout()
    return fig


def plot_roc_curves(y_true, probs, title="ROC curves on the test set"):
    """All models on one ROC plot. probs: dict of model name -> predicted probabilities."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in probs.items():
        RocCurveDisplay.from_predictions(y_true, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_confusion_matrices(y_true, probs, threshold=0.5):
    """One confusion matrix per model, side by side."""
    fig, axes = plt.subplots(1, len(probs), figsize=(4 * len(probs), 3.8), squeeze=False)
    for ax, (name, p) in zip(axes[0], probs.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, (p >= threshold).astype(int),
                                                display_labels=["human", "AI"], ax=ax, colorbar=False)
        ax.set_title(name)
    fig.tight_layout()
    return fig
