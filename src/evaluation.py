"""
Evaluation metrics, confusion matrix statistics, and model configuration comparisons.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    dataset_split: str = "Test",
) -> dict[str, Any]:
    """
    Compute Accuracy, Precision, Recall, Specificity, F1-score, and confusion
    matrix counts (TN, FP, FN, TP) where Positive = Approved (1).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "model": model_name,
        "split": dataset_split,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_samples": int(len(y_true)),
    }


def evaluate_model_suite(
    models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    expert_preds_test: np.ndarray,
) -> pd.DataFrame:
    """
    Compare shallow, pruned, unrestricted, and illustrative expert rule models
    across train, validation, and held-out test metrics.
    """
    rows = []
    for name, clf in models.items():
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        val_acc = accuracy_score(y_val, clf.predict(X_val))
        y_pred_test = clf.predict(X_test)
        test_metrics = compute_classification_metrics(y_test, y_pred_test, name, "Test")
        test_metrics["train_accuracy"] = round(float(train_acc), 4)
        test_metrics["val_accuracy"] = round(float(val_acc), 4)
        test_metrics["depth"] = int(clf.get_depth())
        test_metrics["n_leaves"] = int(clf.get_n_leaves())
        rows.append(test_metrics)

    expert_metrics = compute_classification_metrics(
        y_test, expert_preds_test, "Illustrative Expert Rules", "Test"
    )
    expert_metrics["train_accuracy"] = np.nan
    expert_metrics["val_accuracy"] = np.nan
    expert_metrics["depth"] = np.nan
    expert_metrics["n_leaves"] = 4
    rows.append(expert_metrics)

    return pd.DataFrame(rows)
