"""Metrics for classification and for the accident prioritization task."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

CLASSES = [1, 2, 3, 4]


def classification_metrics(y_true, y_pred, proba=None, classes=CLASSES):
    """Main multiclass metrics. `proba` has one column per class in `classes` order."""
    y_true = np.asarray(y_true)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=classes, zero_division=0),
    }
    if proba is not None:
        proba = np.asarray(proba)
        idx3, idx4 = classes.index(3), classes.index(4)
        result["pr_auc_class3"] = average_precision_score(y_true == 3, proba[:, idx3])
        result["pr_auc_class4"] = average_precision_score(y_true == 4, proba[:, idx4])
        high_score = proba[:, idx3] + proba[:, idx4]
        result["pr_auc_high_3_4"] = average_precision_score(np.isin(y_true, [3, 4]), high_score)
        result["roc_auc_ovr_macro"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                                    average="macro", labels=classes)
    return result


def per_class_report(y_true, y_pred, classes=CLASSES):
    """Per-class precision, recall and F1 as a small table."""
    return pd.DataFrame({
        "precision": precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0),
        "recall": recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0),
        "f1": f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0),
        "support": [int(np.sum(np.asarray(y_true) == c)) for c in classes],
    }, index=pd.Index(classes, name="Severity"))


def capture_at_k(y_high, score, k):
    """Select the top k share of accidents by score and measure how many high-severity ones we catch.

    recall_at_k  (capture rate) = high-severity accidents in the top k / all high-severity accidents
    precision_at_k              = share of selected accidents that are high severity
    lift                        = precision_at_k / base rate (how many times better than random)
    empty_dispatch_share        = share of selected accidents with low severity (1 - precision_at_k)
    """
    y_high = np.asarray(y_high).astype(int)
    score = np.asarray(score)
    n_select = int(round(k * len(score)))
    order = np.argsort(-score, kind="stable")[:n_select]
    captured = y_high[order].sum()
    base_rate = y_high.mean()
    precision_k = captured / n_select
    return {
        "top_k": k,
        "n_selected": n_select,
        "high_in_selection": int(captured),
        "recall_at_k": captured / y_high.sum(),
        "precision_at_k": precision_k,
        "lift": precision_k / base_rate,
        "empty_dispatch_share": 1 - precision_k,
        "random_recall": k,
        "base_rate": base_rate,
    }


def prioritization_table(y_high, score, ks=(0.05, 0.10, 0.20)):
    return pd.DataFrame([capture_at_k(y_high, score, k) for k in ks])


def dispatch_cost(y_high, score, threshold, cost_miss, cost_false):
    """Total cost when we dispatch to every accident with score >= threshold.

    cost_miss  : cost of NOT dispatching to a high-severity accident (false negative)
    cost_false : cost of dispatching to a low-severity accident (false positive)
    """
    y_high = np.asarray(y_high).astype(int)
    dispatch = np.asarray(score) >= threshold
    fn = np.sum((~dispatch) & (y_high == 1))
    fp = np.sum(dispatch & (y_high == 0))
    tp = np.sum(dispatch & (y_high == 1))
    return {
        "threshold": threshold,
        "dispatch_share": dispatch.mean(),
        "recall_high": tp / max(1, y_high.sum()),
        "precision_high": tp / max(1, dispatch.sum()),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "total_cost": cost_miss * fn + cost_false * fp,
        "cost_per_accident": (cost_miss * fn + cost_false * fp) / len(y_high),
    }


def best_cost_threshold(y_high, score, cost_miss, cost_false, thresholds=None):
    """Try many thresholds and return the one with the lowest total cost (plus the full curve)."""
    if thresholds is None:
        thresholds = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
    curve = pd.DataFrame([dispatch_cost(y_high, score, t, cost_miss, cost_false) for t in thresholds])
    best = curve.loc[curve["total_cost"].idxmin()]
    return best, curve
