"""Unit test cho src/stat_tests.py và src/eval_metrics.py (revision V2, Phase 3 / Phase 10)."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from stat_tests import (validate_paired, align_by_id, delong_paired, mcnemar_paired,
                        nadeau_bengio_ttest, corrected_mean_ci, holm_adjust, bonferroni_adjust)
from eval_metrics import expected_calibration_error, calibration_slope_intercept, full_metric_set


def _synthetic(n=2000, pos=0.4, sep_a=1.5, sep_b=0.5, seed=0):
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < pos).astype(int)
    a = rng.randn(n) + sep_a * y
    b = rng.randn(n) + sep_b * y
    return y, a, b


# ---------------- DeLong ----------------
def test_delong_identical_models():
    y, a, _ = _synthetic()
    r = delong_paired(y, a, a.copy())
    assert r["auc_diff"] == pytest.approx(0.0, abs=1e-12)
    assert r["p_value"] == pytest.approx(1.0)
    assert r["ci_lower"] == pytest.approx(0.0, abs=1e-12) and r["ci_upper"] == pytest.approx(0.0, abs=1e-12)


def test_delong_worse_model_detected_with_ci_excluding_zero():
    y, a, b = _synthetic()
    r = delong_paired(y, a, b)
    assert r["auc_diff"] > 0.1
    assert r["p_value"] < 1e-6
    assert r["ci_lower"] > 0
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a), abs=1e-9)
    # đổi chiều ⇒ chênh lệch đổi dấu, cùng p-value
    r2 = delong_paired(y, b, a)
    assert r2["auc_diff"] == pytest.approx(-r["auc_diff"])
    assert r2["p_value"] == pytest.approx(r["p_value"])


def test_delong_missing_class_raises():
    with pytest.raises(ValueError, match="một lớp"):
        delong_paired(np.zeros(50, dtype=int), np.random.rand(50), np.random.rand(50))


def test_delong_imbalanced_matches_sklearn_auc():
    y, a, b = _synthetic(n=6000, pos=0.03, seed=3)
    assert y.sum() > 50
    r = delong_paired(y, a, b)
    assert r["auc_a"] == pytest.approx(roc_auc_score(y, a), abs=1e-9)
    assert r["auc_b"] == pytest.approx(roc_auc_score(y, b), abs=1e-9)
    assert r["ci_lower"] < r["auc_diff"] < r["ci_upper"]


def test_length_mismatch_raises():
    y, a, b = _synthetic(n=100)
    with pytest.raises(ValueError, match="không khớp"):
        delong_paired(y, a, b[:-1])
    with pytest.raises(ValueError):
        mcnemar_paired(y, a[:-3], b)


def test_nan_and_nonbinary_rejected():
    y, a, b = _synthetic(n=100)
    a2 = a.copy(); a2[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_paired(y, a2, b)
    with pytest.raises(ValueError, match="nhị phân"):
        validate_paired(np.arange(100) % 3, a, b)


def test_prediction_order_mismatch_detected_and_fixed_by_id():
    y, a, b = _synthetic(n=500)
    ids = np.arange(500)
    perm = np.random.RandomState(1).permutation(500)
    # Mô hình B xuất dự đoán theo thứ tự khác
    b_shuffled, ids_b = b[perm], ids[perm]
    naive = delong_paired(y, a, b_shuffled)      # SAI: ghép nhầm quan sát
    y2, a2, b2 = align_by_id(ids, a, ids_b, b_shuffled, dict(zip(ids, y)))
    fixed = delong_paired(y2, a2, b2)
    truth = delong_paired(y, a, b)
    assert fixed["auc_diff"] == pytest.approx(truth["auc_diff"])
    assert abs(naive["auc_b"] - 0.5) < 0.1 and truth["auc_b"] > 0.6   # ghép nhầm làm AUC của B về ~0.5


def test_align_by_id_rejects_different_sets_and_duplicates():
    with pytest.raises(ValueError):
        align_by_id([1, 2, 3], [.1, .2, .3], [1, 2, 4], [.1, .2, .3], {1: 0, 2: 1, 3: 1, 4: 0})
    with pytest.raises(ValueError):
        align_by_id([1, 1, 3], [.1, .2, .3], [1, 2, 3], [.1, .2, .3], {1: 0, 2: 1, 3: 1})


# ---------------- McNemar ----------------
def test_mcnemar_identical_and_counts():
    y, a, b = _synthetic()
    p = 1 / (1 + np.exp(-a))
    same = mcnemar_paired(y, p, p.copy())
    assert same["discordant"] == 0 and same["p_value"] == 1.0
    q = 1 / (1 + np.exp(-b))
    r = mcnemar_paired(y, p, q)
    assert r["a_correct_b_wrong"] + r["a_wrong_b_correct"] == r["discordant"] > 0
    assert r["a_correct_b_wrong"] > r["a_wrong_b_correct"]
    assert r["p_value"] < 1e-6


def test_mcnemar_exact_vs_chi2_agree_roughly_for_large_counts():
    y, a, b = _synthetic(n=4000, seed=5)
    pa, pb = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b))
    e = mcnemar_paired(y, pa, pb, exact=True)["p_value"]
    c = mcnemar_paired(y, pa, pb, exact=False)["p_value"]
    assert (e < 0.05) == (c < 0.05)


# ---------------- Nadeau–Bengio ----------------
def test_nadeau_bengio_more_conservative_than_naive_t():
    from scipy import stats
    rng = np.random.RandomState(0)
    d = 0.01 + 0.01 * rng.randn(25)
    nb = nadeau_bengio_ttest(d, n_train=800, n_test=200)
    naive = stats.ttest_1samp(d, 0.0)
    assert nb["p_value"] > naive.pvalue
    assert nb["ci_lower"] < nb["mean_diff"] < nb["ci_upper"]
    assert nb["df"] == 24
    # công thức
    expected_se = np.sqrt((1 / 25 + 200 / 800) * d.var(ddof=1))
    assert nb["se_corrected"] == pytest.approx(expected_se)


def test_nadeau_bengio_zero_difference_and_constant():
    r = nadeau_bengio_ttest(np.zeros(10), 80, 20)
    assert r["p_value"] == 1.0 and r["mean_diff"] == 0.0
    with pytest.raises(ValueError):
        nadeau_bengio_ttest([0.1], 80, 20)


def test_corrected_ci_wider_than_naive():
    v = np.random.RandomState(1).normal(0.8, 0.01, 25)
    c = corrected_mean_ci(v, 800, 200)
    naive_half = 2.064 * v.std(ddof=1) / np.sqrt(25)
    assert (c["ci_upper"] - c["ci_lower"]) / 2 > naive_half


# ---------------- Multiple testing ----------------
def test_holm_and_bonferroni():
    p = [0.01, 0.04, 0.03, 0.20]
    h = holm_adjust(p)
    assert h == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert all(hh >= pp for hh, pp in zip(h, p))
    assert bonferroni_adjust(p) == pytest.approx([0.04, 0.16, 0.12, 0.8])
    assert max(holm_adjust([0.9, 0.9])) <= 1.0


# ---------------- eval_metrics ----------------
def test_ece_perfect_and_bad():
    rng = np.random.RandomState(0)
    p = rng.rand(20000)
    y = (rng.rand(20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.2, 0, 1)) > 0.2


def test_calibration_slope_near_one_for_calibrated():
    rng = np.random.RandomState(2)
    z = rng.randn(20000)
    p = 1 / (1 + np.exp(-z))
    y = (rng.rand(20000) < p).astype(int)
    s, i = calibration_slope_intercept(y, p)
    assert abs(s - 1) < 0.08 and abs(i) < 0.08
    s2, _ = calibration_slope_intercept(y, 1 / (1 + np.exp(-3 * z)))  # quá tự tin ⇒ slope < 1
    assert s2 < 0.6


def test_full_metric_set_keys_and_errors():
    y, a, _ = _synthetic()
    m = full_metric_set(y, 1 / (1 + np.exp(-a)))
    for k in ["roc_auc", "average_precision", "brier", "log_loss", "f1", "sensitivity",
              "specificity", "ece", "calibration_slope", "calibration_intercept"]:
        assert k in m
    with pytest.raises(ValueError):
        full_metric_set(np.zeros(10, dtype=int), np.random.rand(10))
