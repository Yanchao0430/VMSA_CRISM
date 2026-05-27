import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report, confusion_matrix

def compute_metrics(y_true, y_pred):
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "OA": float(accuracy_score(y_true, y_pred) * 100.0),
        "AA": float(rep["macro avg"]["recall"] * 100.0),
        "F1": float(rep["macro avg"]["f1-score"] * 100.0),
        "kappa": float(cohen_kappa_score(y_true, y_pred) * 100.0),
    }

def compute_confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)

def summarize_metrics(metrics_list):
    out = {}
    for k in ["OA", "AA", "F1", "kappa"]:
        vals = np.array([m[k] for m in metrics_list], dtype=float)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    return out
