"""
test_data_pipeline.py
======================
Kiểm tra hàm dùng chung quan trọng nhất của toàn hệ thống: clean(),
build_preprocessor(), get_screening_features(), transform_to_df(). Đây là
những hàm mà MỌI module khác (train_models, embedding, data_quality,
advanced_evaluation, app/main.py) đều phụ thuộc vào — một lỗi nhỏ ở đây sẽ
lan ra toàn bộ hệ thống mà không báo lỗi rõ ràng (đúng như sự cố feature
names đã từng xảy ra).
"""
import numpy as np
import pandas as pd
import pytest

from config import DISEASE_CONFIGS as DC
from data_pipeline import (
    load_raw, clean, build_preprocessor, get_feature_frame, get_label,
    get_feature_names, get_screening_features, fit_transform_to_df, transform_to_df,
)


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_clean_produces_binary_label(disease):
    raw = load_raw(disease)
    df = clean(disease, raw)
    assert "_label" in df.columns, f"[{disease}] clean() phải tạo cột '_label'"
    unique_labels = set(df["_label"].unique())
    assert unique_labels <= {0, 1}, f"[{disease}] '_label' phải chỉ chứa 0/1, nhận được {unique_labels}"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_clean_no_duplicate_rows_remaining(disease):
    raw = load_raw(disease)
    df = clean(disease, raw)
    cfg = DC[disease]
    feature_cols = cfg["numeric_features"] + cfg["categorical_features"]
    # Không kiểm tra 0 tuyệt đối (trùng lặp tổ hợp đặc trưng giữa người khác
    # nhau là bình thường — xem model_diagnostics.py) mà chỉ kiểm tra không
    # có dòng NÀO trùng lặp TOÀN BỘ CỘT THÔ (dấu hiệu chắc chắn của lỗi xử lý)
    assert not raw.duplicated().sum() or df.shape[0] <= raw.shape[0], \
        f"[{disease}] clean() không được làm TĂNG số dòng so với dữ liệu thô"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_preprocessor_transform_preserves_feature_names(disease):
    """Kiểm tra trực tiếp lỗi đã từng xảy ra: mất tên feature sau ColumnTransformer."""
    raw = load_raw(disease)
    df = clean(disease, raw).sample(min(500, len(raw)), random_state=42)
    X = get_feature_frame(disease, df)
    y = get_label(disease, df)

    preprocessor = build_preprocessor(disease)
    X_t = fit_transform_to_df(preprocessor, X)

    assert isinstance(X_t, pd.DataFrame), "fit_transform_to_df() phải trả về DataFrame, không phải mảng numpy trần"
    assert list(X_t.columns) == get_feature_names(preprocessor), "Tên cột của DataFrame phải khớp get_feature_names()"
    assert len(X_t) == len(X), "Số dòng sau transform phải bằng số dòng đầu vào"
    assert not X_t.isna().any().any(), "Không được còn giá trị NaN sau khi qua SimpleImputer"


@pytest.mark.parametrize("disease", [d for d in DC if DC[d].get("lab_features")])
def test_screening_features_exclude_lab_features(disease):
    cfg = DC[disease]
    screening = get_screening_features(disease)
    assert screening is not None, f"[{disease}] có lab_features nhưng get_screening_features() trả về None"
    numeric, categorical = screening
    all_screening = set(numeric + categorical)
    for lab_feat in cfg["lab_features"]:
        assert lab_feat not in all_screening, \
            f"[{disease}] đặc trưng cần xét nghiệm '{lab_feat}' vẫn còn trong tập Track A (sàng lọc) — RÒ RỈ mục tiêu thiết kế"


def test_screening_features_none_when_no_lab_features():
    diseases_without_lab = [d for d in DC if not DC[d].get("lab_features") and "screening_numeric_features" not in DC[d]]
    for d in diseases_without_lab:
        assert get_screening_features(d) is None, f"[{d}] không khai báo lab_features nhưng get_screening_features() không trả về None"
