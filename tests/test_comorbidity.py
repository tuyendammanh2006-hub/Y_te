"""
test_comorbidity.py
====================
Khóa lại hành vi: các hàm so sánh liên bệnh (build_unified_population_table,
cross_dataset_shared_features) phải CHỈ bao gồm 3 bộ dữ liệu Kaggle gốc,
KHÔNG bao gồm hypertension_nhanes (cohort đối chứng bên ngoài, không có cột
shared_glucose). Bug đã từng xảy ra: lặp qua toàn bộ DISEASE_CONFIGS (nay có
4 bệnh) khiến NHANES bị kéo vào với 100% NaN ở cột glucose.
"""
from comorbidity import build_unified_population_table, cross_dataset_shared_features


def test_unified_population_table_excludes_nhanes():
    df = build_unified_population_table()
    assert not df["disease"].str.contains("NHANES", case=False, na=False).any()
    assert set(df["disease"].unique()) == {"Tăng huyết áp", "Bệnh tim mạch", "Đái tháo đường"}


def test_unified_population_table_no_nan_glucose():
    df = build_unified_population_table()
    assert df["glucose"].isna().sum() == 0


def test_cross_dataset_shared_features_excludes_nhanes():
    df = cross_dataset_shared_features()
    assert "hypertension_nhanes" not in set(df["disease"].unique())
    assert set(df["disease"].unique()) == {"hypertension", "cardio", "diabetes"}
