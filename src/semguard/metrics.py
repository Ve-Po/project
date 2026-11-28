import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score


def binary_metrics(y_true, scores, threshold: float):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if len(y) == 0:
        raise ValueError("Нет валидных scores")
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    result = {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "precision": precision, "recall": recall, "f1": f1,
              "false_positive_rate": fp / max(fp + tn, 1)}
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, s))
        result["average_precision"] = float(average_precision_score(y, s))
    return result


def threshold_for_target_recall(y_true, scores, target_recall=0.95):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    eligible = np.where(recall[:-1] >= target_recall)[0]
    if len(eligible) == 0:
        return float(np.min(scores))
    # Among thresholds that achieve required recall choose the largest one (usually fewer alarms).
    return float(thresholds[eligible[-1]])
