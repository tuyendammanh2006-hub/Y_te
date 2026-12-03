"""Test Group CV theo vector đặc trưng trùng (revision V3)."""
import group_cv_check as gcc


def test_group_cv_has_zero_feature_overlap():
    res = gcc.compare_cv_vs_group_cv("diabetes", track="screening", model_name="LogisticRegression", n_splits=3, seed=42)
    assert res["stratified_group_kfold"]["max_test_feature_overlap_rows"] == 0
    assert res["stratified_group_kfold"]["mean_test_feature_overlap_rows"] == 0.0
    assert 0.5 < res["stratified_group_kfold"]["oof_auc"] < 1.0
