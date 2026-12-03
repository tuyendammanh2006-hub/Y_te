"""
stat_tests.py
=============
Kiểm định thống kê cho so sánh mô hình (revision V2, Phase 1F + Phase 3).

Quy ước diễn giải (QUAN TRỌNG):
- DeLong / McNemar giả định các quan sát độc lập và hai bộ dự đoán ghép cặp trên CÙNG
  một tập quan sát chưa dùng để huấn luyện/chọn mô hình. Chỉ nên dùng làm kiểm định
  XÁC NHẬN trên locked test độc lập. Trên dự đoán OOF của CV, kết quả chỉ là EXPLORATORY.
- Với thiết kế (repeated) k-fold CV dùng kiểm định t hiệu chỉnh Nadeau–Bengio (2003):
  phương sai của trung bình chênh lệch được nhân thêm hệ số (1/J + n_test/n_train) thay
  vì 1/J, vì các fold/lần lặp có tập huấn luyện chồng lấn nên không độc lập.
"""
import numpy as np
from scipy import stats


# --------------------------------------------------------------------------
# Kiểm tra đầu vào / căn chỉnh
# --------------------------------------------------------------------------
def validate_paired(y_true, pred_a, pred_b):
    y = np.asarray(y_true)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError(f"Số mẫu không khớp: y={len(y)}, A={len(a)}, B={len(b)}")
    if len(y) == 0:
        raise ValueError("Dữ liệu rỗng")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("Dự đoán chứa NaN")
    classes = np.unique(y)
    if not set(classes.tolist()) <= {0, 1}:
        raise ValueError("y_true phải nhị phân {0,1}")
    if len(classes) < 2:
        raise ValueError("y_true chỉ có một lớp: AUC/DeLong không xác định")
    return y.astype(int), a, b


def align_by_id(ids_a, pred_a, ids_b, pred_b, y_by_id):
    """Căn chỉnh 2 bộ dự đoán theo id quan sát (dùng khi thứ tự khác nhau).
    y_by_id: dict {id: label}. Chỉ giữ id có mặt ở cả hai; ném lỗi nếu id lặp."""
    ids_a, ids_b = list(ids_a), list(ids_b)
    if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
        raise ValueError("id quan sát bị lặp")
    da = dict(zip(ids_a, np.asarray(pred_a, dtype=float)))
    db = dict(zip(ids_b, np.asarray(pred_b, dtype=float)))
    common = [i for i in ids_a if i in db]
    if len(common) != len(ids_a) or len(common) != len(ids_b):
        raise ValueError("Hai mô hình không dự đoán trên cùng tập quan sát")
    return (np.array([y_by_id[i] for i in common]),
            np.array([da[i] for i in common]),
            np.array([db[i] for i in common]))


# --------------------------------------------------------------------------
# DeLong (Sun & Xu 2014)
# --------------------------------------------------------------------------
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and z[j] == z[j + 1]:
            j += 1
        t[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(n)
    out[order] = t
    return out


def _delong_cov(preds, y):
    order = np.argsort(-y, kind="mergesort")
    preds = preds[:, order]
    ys = y[order]
    m = int((ys == 1).sum())
    n = len(ys) - m
    k = preds.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov), m, n


def delong_paired(y_true, pred_a, pred_b, alpha=0.05):
    """So sánh AUC ghép cặp. Trả: auc_a, auc_b, diff, se, CI(1-alpha), z, p, effect size.
    Hai mô hình giống hệt nhau ⇒ diff=0, p=1, CI=[0,0]."""
    y, a, b = validate_paired(y_true, pred_a, pred_b)
    aucs, cov, m, n = _delong_cov(np.vstack([a, b]), y)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if var <= 1e-18:
        se, z, p = 0.0, 0.0, 1.0 if abs(diff) < 1e-12 else 0.0
        lo = hi = diff
    else:
        se = float(np.sqrt(var))
        z = diff / se
        p = float(2 * stats.norm.sf(abs(z)))
        zc = stats.norm.ppf(1 - alpha / 2)
        lo, hi = diff - zc * se, diff + zc * se
    return {
        "method": "DeLong (Sun & Xu 2014), paired",
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "auc_diff": diff, "se": se, "ci_level": 1 - alpha,
        "ci_lower": float(lo), "ci_upper": float(hi),
        "z": float(z), "p_value": float(p),
        "n_positive": m, "n_negative": n,
        "assumption_note": ("Giả định quan sát độc lập và dự đoán từ mô hình không huấn luyện trên "
                            "các quan sát này. Không hợp lệ cho xác nhận nếu dùng dự đoán OOF của "
                            "các fold có tập huấn luyện chồng lấn (khi đó chỉ là EXPLORATORY)."),
    }


# --------------------------------------------------------------------------
# McNemar
# --------------------------------------------------------------------------
def mcnemar_paired(y_true, prob_a, prob_b, threshold=0.5, exact=True):
    """McNemar trên đúng/sai tại ngưỡng cố định. exact=True dùng kiểm định nhị thức chính xác."""
    y, a, b = validate_paired(y_true, prob_a, prob_b)
    ca = ((a >= threshold).astype(int) == y)
    cb = ((b >= threshold).astype(int) == y)
    n01 = int(np.sum(ca & ~cb))   # A đúng, B sai
    n10 = int(np.sum(~ca & cb))   # A sai, B đúng
    disc = n01 + n10
    if disc == 0:
        p, stat = 1.0, 0.0
    elif exact:
        p = float(stats.binomtest(min(n01, n10), disc, 0.5, alternative="two-sided").pvalue)
        stat = float(min(n01, n10))
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / disc
        p = float(stats.chi2.sf(stat, 1))
    return {"method": "McNemar exact binomial" if exact else "McNemar chi2 (continuity)",
            "a_correct_b_wrong": n01, "a_wrong_b_correct": n10, "discordant": disc,
            "statistic": float(stat), "p_value": float(p), "threshold": threshold}


# --------------------------------------------------------------------------
# Nadeau–Bengio corrected resampled t-test
# --------------------------------------------------------------------------
def nadeau_bengio_ttest(diffs, n_train, n_test, alpha=0.05):
    """diffs: chênh lệch metric (A−B) trên mỗi (repeat, fold), J phần tử.
    t = mean / sqrt((1/J + n_test/n_train) * s²), df = J−1."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        raise ValueError("Cần ≥2 chênh lệch")
    mean = float(d.mean())
    s2 = float(d.var(ddof=1))
    factor = 1.0 / J + n_test / n_train
    se = float(np.sqrt(factor * s2))
    if se == 0.0:
        t, p = (0.0, 1.0) if abs(mean) < 1e-12 else (float("inf"), 0.0)
        lo = hi = mean
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df=J - 1))
        tc = stats.t.ppf(1 - alpha / 2, df=J - 1)
        lo, hi = mean - tc * se, mean + tc * se
    sd = float(np.sqrt(s2))
    return {
        "method": "Nadeau-Bengio corrected resampled t-test",
        "n_resamples": J, "mean_diff": mean, "sd_diff": sd, "se_corrected": se,
        "ci_level": 1 - alpha, "ci_lower": float(lo), "ci_upper": float(hi),
        "t": float(t), "df": J - 1, "p_value": float(p),
        "cohens_dz": float(mean / sd) if sd > 0 else float("nan"),
        "n_test_over_n_train": float(n_test / n_train),
    }


def corrected_mean_ci(values, n_train, n_test, alpha=0.05):
    """CI cho trung bình metric qua (repeat, fold) với phương sai hiệu chỉnh Nadeau–Bengio."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    J = len(v)
    if J < 2:
        return {"mean": float(v.mean()) if J else float("nan"), "ci_lower": float("nan"),
                "ci_upper": float("nan"), "n_resamples": J, "sd": float("nan")}
    se = float(np.sqrt((1.0 / J + n_test / n_train) * v.var(ddof=1)))
    tc = stats.t.ppf(1 - alpha / 2, df=J - 1)
    m = float(v.mean())
    return {"mean": m, "sd": float(v.std(ddof=1)), "se_corrected": se,
            "ci_lower": m - tc * se, "ci_upper": m + tc * se, "n_resamples": J,
            "ci_level": 1 - alpha, "method": "t-interval, Nadeau-Bengio corrected variance"}


# --------------------------------------------------------------------------
# Đa kiểm định
# --------------------------------------------------------------------------
def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def bonferroni_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    return np.minimum(1.0, p * len(p)).tolist()
