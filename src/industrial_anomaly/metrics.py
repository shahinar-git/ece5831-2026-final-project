"""Image-level and pixel-level metrics for anomaly detection."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(labels, scores, threshold):
    labels = np.asarray(labels).astype(bool)
    predicted = np.asarray(scores) >= threshold
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def evaluate_outputs(outputs, threshold):
    labels, scores = outputs["labels"], outputs["scores"]
    pixel_labels = outputs["masks"].reshape(-1).astype(int)
    pixel_scores = outputs["maps"].reshape(-1)
    result = {"image": binary_metrics(labels, scores, threshold)}
    result["image"]["roc_auc"] = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None
    result["image"]["average_precision"] = float(average_precision_score(labels, scores)) if labels.sum() else None
    result["pixel"] = {
        "roc_auc": float(roc_auc_score(pixel_labels, pixel_scores)) if len(np.unique(pixel_labels)) == 2 else None,
        "average_precision": float(average_precision_score(pixel_labels, pixel_scores)) if pixel_labels.sum() else None,
    }
    return result
