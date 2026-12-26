import json
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_recall_curve,
)

def evaluate(y_true, y_pred, y_proba=None):
    """Calculate a dictionary of evaluation metrics.

    Parameters
    ----------
    y_true : array‑like
        Ground‑truth labels (0 = real, 1 = fake).
    y_pred : array‑like
        Predicted class labels.
    y_proba : array‑like, optional
        Predicted probability for the positive class (fake). Required for ROC‑AUC and PR‑curve.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = None
        pr, rc, _ = precision_recall_curve(y_true, y_proba)
        metrics["precision_curve"] = pr.tolist()
        metrics["recall_curve"] = rc.tolist()
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True)
    return metrics
