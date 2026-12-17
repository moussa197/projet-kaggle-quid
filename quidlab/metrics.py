"""La métrique officielle, calculée exactement comme la compétition le demande."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, mean_squared_log_error, roc_auc_score


def score(metric, y_true, pred):
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, pred))
    if metric == "accuracy":
        return float(accuracy_score(y_true, pred))
    if metric == "f1_macro":
        return float(f1_score(y_true, pred, average="macro"))
    if metric == "mae":
        return float(mean_absolute_error(y_true, pred))
    if metric == "rmse":
        return float(np.sqrt(mean_squared_error(y_true, pred)))
    if metric == "rmsle":
        return float(np.sqrt(mean_squared_log_error(y_true, np.clip(pred, 0, None))))
    raise ValueError(metric)
