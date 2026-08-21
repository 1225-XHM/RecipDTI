from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PAPER_METRICS = ("AUROC", "AUPRC", "Accuracy", "Precision", "Recall", "F1")


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> Mapping[str, float]:
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities).reshape(-1).astype(float)
    if labels.shape != probabilities.shape:
        raise ValueError("Labels and probabilities must have the same shape.")
    if labels.size == 0:
        raise ValueError("At least one prediction is required.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between zero and one.")

    predictions = (probabilities >= threshold).astype(int)
    result: dict[str, float] = {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(precision_score(labels, predictions, zero_division=0)),
        "Recall": float(recall_score(labels, predictions, zero_division=0)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
    }
    if np.unique(labels).size > 1:
        result["AUROC"] = float(roc_auc_score(labels, probabilities))
        result["AUPRC"] = float(average_precision_score(labels, probabilities))
    else:
        result["AUROC"] = float("nan")
        result["AUPRC"] = float("nan")
    return {name: result[name] for name in PAPER_METRICS}
