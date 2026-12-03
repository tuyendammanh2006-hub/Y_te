"""
test_config.py
===============
Kiểm tra tính toàn vẹn của cấu hình trong config.py — bắt lỗi sớm nếu ai đó
thêm 1 bệnh mới mà quên khai báo đủ trường bắt buộc, hoặc đặt sai kiểu dữ
liệu (lỗi này rất dễ xảy ra và khó phát hiện bằng mắt thường khi config.py
ngày càng dài).
"""
import os
import pytest
from config import DISEASE_CONFIGS as DC, RAW_DIR, MODEL_ZOO


REQUIRED_KEYS = ["label_vi", "endpoint_type", "screening_status", "raw_file", "target", "positive_label",
                 "numeric_features", "categorical_features", "shared_map"]


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_disease_config_has_required_keys(disease):
    cfg = DC[disease]
    for key in REQUIRED_KEYS:
        assert key in cfg, f"[{disease}] thiếu trường bắt buộc '{key}' trong config.py"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_disease_config_feature_lists_not_empty(disease):
    cfg = DC[disease]
    assert len(cfg["numeric_features"]) > 0, f"[{disease}] numeric_features rỗng"
    assert isinstance(cfg["categorical_features"], list), f"[{disease}] categorical_features phải là list"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_disease_config_no_duplicate_features(disease):
    cfg = DC[disease]
    all_feats = cfg["numeric_features"] + cfg["categorical_features"]
    assert len(all_feats) == len(set(all_feats)), f"[{disease}] có đặc trưng bị khai báo trùng lặp giữa numeric/categorical"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_raw_file_exists(disease):
    cfg = DC[disease]
    path = os.path.join(RAW_DIR, cfg["raw_file"])
    assert os.path.exists(path), f"[{disease}] không tìm thấy file dữ liệu thô: {path}"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_lab_features_are_subset_or_disjoint_declared(disease):
    """Nếu có khai báo lab_features, chúng phải là 1 phần của numeric hoặc
    categorical (đối với bệnh dùng chung tập input) HOẶC được loại trừ có chủ
    đích (như hypertension_nhanes) — test này chỉ đảm bảo lab_features (nếu
    có) không chứa tên cột không tồn tại ở đâu cả trong cấu hình bệnh đó."""
    cfg = DC[disease]
    lab = cfg.get("lab_features", [])
    if not lab:
        return
    known_cols = set(cfg["numeric_features"]) | set(cfg["categorical_features"]) | set(cfg.get("defining_features", []))
    for feat in lab:
        assert feat in known_cols or feat in cfg.get("defining_features", []), \
            f"[{disease}] lab_features chứa '{feat}' không xuất hiện ở numeric/categorical/defining_features"


def test_model_zoo_not_empty():
    assert len(MODEL_ZOO) >= 3, "MODEL_ZOO cần ít nhất 3 thuật toán để so sánh có ý nghĩa"


def test_endpoint_metadata_is_explicit_and_supported():
    supported_endpoint_types = {
        "synthetic_diagnostic_label",
        "survey_diagnostic_label",
        "diagnostic_proxy",
        "derived_clinical_label",
        "education_resample_not_valid_for_population_inference",
        "single_visit_survey_measured_elevated_bp_not_confirmed_diagnosis",
        "unverified_source_label",
    }
    supported_screening_statuses = {
        "not_recommended",
        "screening_candidate",
        "screening_candidate_only_without_defining_labs",
        "deprecated_source_not_for_primary_inference",
        "research_dataset_not_clinical_external_validation",
    }
    for disease, cfg in DC.items():
        assert cfg["endpoint_type"] in supported_endpoint_types, disease
        assert cfg["screening_status"] in supported_screening_statuses, disease


def test_defining_features_are_not_silently_used_as_screening_inputs():
    for disease, cfg in DC.items():
        defining = set(cfg.get("defining_features", []))
        if cfg["screening_status"] == "screening_candidate_only_without_defining_labs":
            lab_features = set(cfg.get("lab_features", []))
            assert defining <= lab_features, (
                f"[{disease}] biến định nghĩa nhãn phải nằm trong lab_features để bị loại khỏi Track A"
            )
