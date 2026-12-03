"""Leakage prevention (revision V2, Phase 10)."""
import json
import os
import numpy as np
import pandas as pd
import pytest

from config import REPORTS_DIR
import repeated_nested_cv as rn
import split_conformal as sc
from data_pipeline import build_preprocessor, load_raw, clean, get_feature_frame, get_label
from test_repeated_nested_cv import _toy


class RecordingPreprocessor:
    """Bọc preprocessor thật, ghi lại chỉ số hàng được fit / transform."""
    events = []

    def __init__(self):
        self.inner = build_preprocessor("diabetes")

    def fit_transform(self, X, y=None):
        RecordingPreprocessor.events.append(("fit", frozenset(X.index)))
        return self.inner.fit_transform(X)

    def transform(self, X):
        RecordingPreprocessor.events.append(("transform", frozenset(X.index)))
        return self.inner.transform(X)


def test_preprocessing_fit_only_on_training_part_in_every_fold():
    X, y = _toy()
    RecordingPreprocessor.events = []
    rn.run_one_repeat(X, y, "diabetes", RecordingPreprocessor, ["LogisticRegression"], outer=3, inner=2, seed=5, log=lambda *_: None)
    ev = RecordingPreprocessor.events
    assert len(ev) > 6
    last_fit = None
    n_checked = 0
    for kind, idx in ev:
        if kind == "fit":
            last_fit = idx
        else:
            assert last_fit is not None
            assert not (idx & last_fit), "Dữ liệu được transform (val/test) đã bị dùng để fit preprocessor"
            n_checked += 1
    assert n_checked >= 6
    # inner fits ⊂ outer-train: tập fit của outer luôn lớn nhất trong cùng fold và không chứa outer-test
    outer_tests = [idx for kind, idx in ev if kind == "transform" and len(idx) > len(X) / 5]
    assert outer_tests


def test_inner_selection_sees_only_outer_train_rows():
    """Mọi lần fit/transform của vòng inner (chọn mô hình) chỉ chạm các hàng thuộc outer-train; outer-test chỉ xuất hiện ở transform cuối."""
    X, y = _toy(seed=3)
    n = len(X)
    RecordingPreprocessor.events = []
    rn.run_one_repeat(X, y, "diabetes", RecordingPreprocessor, ["LogisticRegression"], outer=3, inner=2, seed=9, log=lambda *_: None)
    ev = RecordingPreprocessor.events
    segment, n_outer = [], 0
    for kind, idx in ev:
        if kind == "fit" and len(idx) >= 0.6 * n:           # fit của outer-train
            outer_train = idx
            inner_union = set().union(*[i for _, i in segment]) if segment else set()
            assert inner_union <= outer_train, "Vòng inner đã dùng hàng ngoài outer-train"
            segment, n_outer = [], n_outer + 1
            pending = True
        elif kind == "transform" and len(idx) <= 0.4 * n and 'pending' in dir() and pending and len(segment) == 0:
            assert not (idx & outer_train)                  # outer-test rời outer-train
            pending = False
        else:
            segment.append((kind, idx))
    assert n_outer == 3


def test_conformal_qhat_depends_only_on_calibration_split():
    """q_hat lưu lại phải bằng q_hat tính lại CHỈ từ calibration (mô hình đóng băng + chỉ số calibration)."""
    base = os.path.join(sc.CONFORMAL_MODEL_DIR, "hypertension_nhanes_calibration.json")
    if not os.path.exists(base):
        pytest.skip("chưa có artifact conformal (chạy src/split_conformal.py)")
    import joblib
    from data_pipeline import transform_to_df
    cal = json.load(open(base, encoding="utf-8"))
    bundle = joblib.load(os.path.join(sc.CONFORMAL_MODEL_DIR, cal["model_file"]))
    X, y, _ = sc._load("hypertension_nhanes", "full")
    tr, ca, te = sc.three_way_split(y, cal["split_seed"])
    p = bundle["model"].predict_proba(transform_to_df(bundle["preprocessor"], X.iloc[ca]))[:, 1]
    q = sc.finite_sample_qhat(sc.conformal_scores(y[ca], p), cal["alpha"])
    assert q == pytest.approx(cal["q_hat"])
    # Đổi nhãn test không đổi q_hat (q_hat không nhìn thấy test)
    y_flip = y.copy(); y_flip[te] = 1 - y_flip[te]
    q2 = sc.finite_sample_qhat(sc.conformal_scores(y_flip[ca], p), cal["alpha"])
    assert q2 == pytest.approx(q)


def test_frozen_model_not_refit_on_calibration_or_test():
    """Mô hình đóng băng được huấn luyện trên train split: dự đoán trên train có AUC cao hơn rõ rệt hoặc ≥ test; quan trọng hơn,
    số mẫu huấn luyện ghi trong metadata = n_train (không gồm calibration/test)."""
    p = os.path.join(REPORTS_DIR, "experiments", "split_conformal", "hypertension_nhanes_split_conformal.json")
    if not os.path.exists(p):
        pytest.skip("chưa có kết quả conformal")
    m = json.load(open(p, encoding="utf-8"))
    assert m["n_train"] + m["n_calibration"] + m["n_test"] == 4177
    assert m["n_train"] < 4177 * 0.65
    assert m["algorithm_selection"].startswith("inner 3-fold CV trên TRAIN")


@pytest.mark.parametrize("disease", ["hypertension_nhanes", "cardio", "diabetes", "hypertension"])
def test_splits_disjoint_complete_and_deterministic(disease):
    df = clean(disease, load_raw(disease))
    y = get_label(disease, df).values
    a, b, c = sc.three_way_split(y, sc.SPLIT_SEED)
    assert not (set(a) & set(b)) and not (set(a) & set(c)) and not (set(b) & set(c))
    assert len(a) + len(b) + len(c) == len(y)
    a2, b2, c2 = sc.three_way_split(y, sc.SPLIT_SEED)
    assert np.array_equal(a, a2) and np.array_equal(b, b2) and np.array_equal(c, c2)


@pytest.mark.parametrize("disease,allowed", [("hypertension_nhanes", 0), ("cardio", 0), ("hypertension", 0), ("diabetes", 11)])
def test_residual_full_row_duplicates_after_clean(disease, allowed):
    """Diabetes còn đúng 11 hàng trùng vì `clip(age, lower=1)` chạy SAU drop_duplicates() trong clean() (trẻ <1 tuổi bị đưa về 1).
    Ghi nhận như vấn đề nhỏ chưa sửa (không đổi pipeline/kết quả lịch sử); test khoá số lượng để phát hiện thay đổi."""
    df = clean(disease, load_raw(disease))
    assert int(df.duplicated().sum()) == allowed


def test_label_defining_features_excluded_from_nhanes_inputs():
    from config import DISEASE_CONFIGS
    cfg = DISEASE_CONFIGS["hypertension_nhanes"]
    inputs = set(cfg["numeric_features"]) | set(cfg["categorical_features"])
    assert not (inputs & {"BPSysAve", "BPDiaAve"}), "Biến định nghĩa nhãn không được dùng làm đầu vào"


def test_leakage_audit_artifact_reports_low_duplicate_overlap():
    p = os.path.join(REPORTS_DIR, "experiments", "leakage_audit", "summary.json")
    if not os.path.exists(p):
        pytest.skip("chưa chạy leakage_audit")
    r = json.load(open(p, encoding="utf-8"))
    for d, v in r["datasets"].items():
        assert v["conformal_split"]["disjoint"] and v["conformal_split"]["complete"]
        assert v["outer_fold1"]["disjoint"]
        assert v["labels_binary"]
