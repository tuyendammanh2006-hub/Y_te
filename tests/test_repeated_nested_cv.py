"""Test thiết kế Repeated Nested CV trên dữ liệu tổng hợp nhỏ (không đụng dữ liệu thật)."""
import numpy as np
import pandas as pd
import pytest

from data_pipeline import build_preprocessor
import repeated_nested_cv as rn


def _toy(n=400, seed=0):
    rng = np.random.RandomState(seed)
    age = rng.uniform(20, 80, n)
    bmi = rng.normal(27, 4, n)
    hb = rng.normal(5.5, 1, n)
    glu = rng.normal(130, 30, n)
    y = (rng.rand(n) < 1 / (1 + np.exp(-(0.05 * (age - 50) + 0.1 * (bmi - 27) + 0.8 * (hb - 5.5))))).astype(int)
    X = pd.DataFrame({"age": age, "bmi": bmi, "HbA1c_level": hb, "blood_glucose_level": glu,
                      "gender": rng.choice(["Male", "Female"], n),
                      "smoking_history": rng.choice(["never", "current", "former"], n),
                      "hypertension": rng.choice([0, 1], n), "heart_disease": rng.choice([0, 1], n)})
    return X, y


def _run(seed):
    X, y = _toy()
    return rn.run_one_repeat(X, y, "diabetes", lambda: build_preprocessor("diabetes"),
                             ["LogisticRegression"], outer=3, inner=2, seed=seed, log=lambda *_: None)


def test_every_observation_predicted_once_per_repeat():
    rec, arr = _run(7)
    assert not np.isnan(arr["nested_prob"]).any()
    assert set(np.unique(arr["fold_id"])) == {0, 1, 2}
    assert len(rec["folds"]) == 3
    assert sum(f["n_test"] for f in rec["folds"]) == len(arr["nested_prob"])
    for f in rec["folds"]:
        assert f["selected_model"] == "LogisticRegression"
        assert f["n_train"] + f["n_test"] == len(arr["nested_prob"])
    for b in rn.BASELINES:
        assert f"prob_{b}" in arr


def test_same_seed_same_output_different_seed_different_folds():
    r1, a1 = _run(11)
    r2, a2 = _run(11)
    r3, a3 = _run(12)
    assert np.allclose(a1["nested_prob"], a2["nested_prob"])
    assert r1["pooled_nested"]["roc_auc"] == r2["pooled_nested"]["roc_auc"]
    assert not np.array_equal(a1["fold_id"], a3["fold_id"])


def test_majority_baseline_is_constant_and_auc_half():
    _, arr = _run(3)
    assert np.unique(np.round(arr["prob_Majority"], 6)).size <= 3  # prior theo fold
    from sklearn.metrics import roc_auc_score
    X, y = _toy()
    # AUC pooled của Majority xấp xỉ 0.5 (khác nhẹ vì prior mỗi fold khác nhau)
    assert abs(roc_auc_score(y, arr["prob_Majority"]) - 0.5) < 0.1


def test_profiles_quick_is_not_official_and_research_is():
    assert rn.get_profile("cardio", "quick")["official"] is False
    assert rn.get_profile("cardio", "research")["official"] is True
    assert "RandomForest" not in rn.get_profile("hypertension", "research")["models"]
    assert rn.get_profile("hypertension", "research")["repeats"] == 3


def test_resume_refuses_mismatched_config(tmp_path):
    out = tmp_path / "quick" / "hypertension_nhanes"
    out.mkdir(parents=True)
    (out / "configuration.json").write_text('{"config_hash": "deadbeef"}')
    with pytest.raises(RuntimeError, match="cấu hình khác"):
        rn.run_repeated_nested_cv("hypertension_nhanes", mode="quick", out_root=str(tmp_path),
                                  log=lambda *_: None)
