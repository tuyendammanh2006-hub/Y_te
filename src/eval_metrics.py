"""
eval_metrics.py
===============
Bộ chỉ số đánh giá dùng chung cho revision V2: ROC-AUC, Average Precision, Brier,
Log Loss, F1, Sensitivity, Specificity, Expected Calibration Error (ECE),
Calibration slope/intercept. Thuần numpy/sklearn, không phụ thuộc dữ liệu dự án.
"""
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss, log_loss, f1_score,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from scipy.optimize import brentq
from scipy.special import expit

EPS = 1e-12


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE với bin rộng bằng nhau trên [0,1]. Giới hạn: phụ thuộc n_bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1], right=False), 0, n_bins - 1)
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.sum() / n * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def calibration_slope_intercept(y_true, y_prob):
    """Hồi quy logistic của y lên logit(p) (gần như không phạt).
    slope≈1, intercept≈0 là hiệu chuẩn tốt. Trả (nan, nan) nếu không ước lượng được."""
    y_true = np.asarray(y_true)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(z, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def calibration_in_the_large(y_true, y_prob):
    """Estimate calibration-in-the-large with logistic slope fixed at 1.

    Finds alpha such that mean(expit(logit(p)+alpha)) equals observed prevalence.
    Positive alpha indicates systematic underprediction; negative indicates overprediction.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-8, 1 - 1e-8)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    z = np.log(p / (1 - p))
    target = float(y.mean())
    fn = lambda a: float(expit(z + a).mean() - target)
    try:
        return float(brentq(fn, -40.0, 40.0))
    except ValueError:
        return float("nan")


def sens_spec(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return float(sens), float(spec)


def full_metric_set(y_true, y_prob, threshold=0.5, n_bins=10):
    """Toàn bộ chỉ số theo Phase 1-D. Yêu cầu y_true có cả 2 lớp."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        raise ValueError("full_metric_set cần y_true có cả hai lớp")
    if np.isnan(y_prob).any():
        raise ValueError("y_prob chứa NaN")
    y_pred = (y_prob >= threshold).astype(int)
    sens, spec = sens_spec(y_true, y_pred)
    slope, intercept = calibration_slope_intercept(y_true, y_prob)
    cil = calibration_in_the_large(y_true, y_prob)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, EPS, 1 - EPS), labels=[0, 1])),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": sens,
        "specificity": spec,
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "calibration_in_the_large": cil,
    }


METRIC_NAMES = ["roc_auc", "average_precision", "brier", "log_loss", "f1",
                "sensitivity", "specificity", "ece", "calibration_slope", "calibration_intercept",
                "calibration_in_the_large"]
