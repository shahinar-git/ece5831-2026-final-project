"""Diagnostic panels and ROC plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay


def save_diagnostic_panels(outputs, destination, count=8):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    order = np.argsort(outputs["scores"])[::-1]
    for index, sample in enumerate(order[:count]):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
        axes[0].imshow(outputs["images"][sample])
        axes[0].set_title("Original input")
        axes[1].imshow(outputs["reconstructions"][sample])
        axes[1].set_title("CAE reconstruction")
        axes[2].imshow(outputs["maps"][sample], cmap="inferno")
        axes[2].set_title("SSIM + absolute residual")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"label={outputs['labels'][sample]}  score={outputs['scores'][sample]:.4f}")
        fig.savefig(destination / f"sample_{index:02d}.png", dpi=140)
        plt.close(fig)


def save_roc_plot(labels, scores, destination):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(labels, scores, ax=ax, name="Image-level")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_title("Image-level anomaly ROC")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
