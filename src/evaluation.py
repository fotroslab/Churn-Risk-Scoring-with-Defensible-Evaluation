"""Metrics for ranking, probability quality, capacity recall, and error analysis."""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

EPS = 1e-15


def rank_metrics(y_true: pd.Series, scores: np.ndarray) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def prob_metrics(y_true: pd.Series, scores: np.ndarray) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def pr_points(y_true: pd.Series, scores: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, p)
    # precision_recall_curve returns len(thresholds) == len(precision) - 1
    return pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )


def calibration_table(y_true: pd.Series, scores: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
    counts, edges = np.histogram(p, bins=n_bins, range=(0.0, 1.0))
    # calibration_curve drops empty bins; align counts to returned bins via digitize.
    used = np.digitize(mean_pred, edges[1:-1], right=True)
    return pd.DataFrame(
        {
            "bin": np.arange(len(frac_pos)),
            "n": [int(counts[min(i, len(counts) - 1)]) for i in used],
            "mean_predicted": mean_pred,
            "fraction_positive": frac_pos,
        }
    )


def metrics_at_threshold(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def find_max_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> dict:
    """Deterministic threshold search over candidate cutoffs from the PR curve."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    _, _, thresholds = precision_recall_curve(y, p)
    candidates = np.unique(np.concatenate([[0.0], thresholds, [1.0]]))
    best = None
    for thr in candidates:
        stats = metrics_at_threshold(y, p, float(thr))
        if best is None or stats["f1"] > best["f1"]:
            best = stats
    best["policy"] = "max_f1_on_development"
    best["n_candidates"] = int(len(candidates))
    return best


def recall_at_capacity(y_true: pd.Series, scores: np.ndarray, k: int) -> dict:
    """Top-k riskiest customers: how many actual churners are captured?

    Deterministic: stable descending sort. k is clipped to the population size.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(scores, dtype=float)
    n = len(y)
    k = int(max(1, min(k, n)))
    order = np.argsort(-p, kind="stable")
    flagged = np.zeros(n, dtype=bool)
    flagged[order[:k]] = True
    captured = int((flagged & (y == 1)).sum())
    total_positives = int((y == 1).sum())
    return {
        "k": k,
        "population": int(n),
        "captured_churners": captured,
        "total_churners": total_positives,
        "recall": float(captured / total_positives) if total_positives else 0.0,
        "precision_at_k": float(captured / k),
    }


def segment_report(eval_df: pd.DataFrame, segment_col: str, score_col: str,
                   label_col: str, threshold: float) -> pd.DataFrame:
    rows = []
    for level, part in eval_df.groupby(segment_col, dropna=False):
        y = part[label_col].to_numpy().astype(int)
        p = part[score_col].to_numpy(dtype=float)
        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "segment": segment_col,
                "level": level,
                "n": int(len(part)),
                "positives": int(y.sum()),
                "prevalence": float(y.mean()),
                "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
                "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
                "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
                "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
                "brier": float(brier_score_loss(y, np.clip(p, EPS, 1 - EPS))),
            }
        )
    return pd.DataFrame(rows).sort_values(["segment", "level"]).reset_index(drop=True)


def error_samples(eval_df: pd.DataFrame, kind: str, k: int = 8) -> pd.DataFrame:
    """Most confident mistakes: FP with highest scores, FN with lowest scores."""
    if kind == "fp":
        part = eval_df[(eval_df["label"] == 0) & (eval_df["flagged"] == 1)]
        part = part.sort_values("p_gbm", ascending=False)
    elif kind == "fn":
        part = eval_df[(eval_df["label"] == 1) & (eval_df["flagged"] == 0)]
        part = part.sort_values("p_gbm", ascending=True)
    else:
        raise ValueError("kind must be 'fp' or 'fn'")
    cols = [
        "customer_id", "Contract", "InternetService", "tenure_band", "tenure",
        "MonthlyCharges", "TotalCharges", "label", "p_lr", "p_gbm",
    ]
    return part[cols].head(k).reset_index(drop=True)
