"""Test Split Conformal (revision V2, Phase 2 / Phase 10)."""
import json
import numpy as np
import pytest

import split_conformal as sc


def test_finite_sample_quantile_exact_rank():
    s = np.arange(1, 10) / 10           # n=9
    assert sc.finite_sample_qhat(s, 0.1) == pytest.approx(0.9)    # k=ceil(10*0.9)=9
    assert sc.finite_sample_qhat(s, 0.5) == pytest.approx(0.5)    # k=ceil(10*0.5)=5
    assert sc.finite_sample_qhat(s, 0.01) == float("inf")         # k=10>n ⇒ +inf
    # không phụ thuộc thứ tự đầu vào
    assert sc.finite_sample_qhat(np.random.RandomState(0).permutation(s), 0.1) == pytest.approx(0.9)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha_raises(bad):
    with pytest.raises(ValueError):
        sc.finite_sample_qhat([0.1, 0.2], bad)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sc.finite_sample_qhat([], 0.1)
    with pytest.raises(ValueError):
        sc.finite_sample_qhat([0.1, np.nan], 0.1)
    with pytest.raises(ValueError):
        sc.prediction_sets([0.2, 1.2], 0.5)
    with pytest.raises(ValueError):
        sc.prediction_sets([0.2, np.nan], 0.5)


def test_three_way_split_is_disjoint_complete_stratified():
    y = (np.random.RandomState(0).rand(1000) < 0.2).astype(int)
    tr, cal, te = sc.three_way_split(y, seed=1)
    assert len(set(tr) | set(cal) | set(te)) == 1000
    assert not (set(tr) & set(cal)) and not (set(tr) & set(te)) and not (set(cal) & set(te))
    for part in (tr, cal, te):
        assert abs(y[part].mean() - y.mean()) < 0.02
    assert abs(len(tr) / 1000 - 0.6) < 0.01 and abs(len(cal) / 1000 - 0.2) < 0.01
    # tái lập
    tr2, cal2, te2 = sc.three_way_split(y, seed=1)
    assert np.array_equal(tr, tr2) and np.array_equal(te, te2)


def test_set_status_distinguishes_empty_from_negative_and_uncertain():
    p = np.array([0.05, 0.5, 0.95, 0.5])
    in0, in1 = sc.prediction_sets(p, 0.6)     # q lớn ⇒ vùng giữa chứa cả 2 nhãn
    st = sc.set_status(in0, in1)
    assert list(st) == ["negative", "uncertain", "positive", "uncertain"]
    in0, in1 = sc.prediction_sets(p, 0.4)     # q < 0.5 ⇒ p=0.5 cho tập rỗng
    st = sc.set_status(in0, in1)
    assert st[1] == "empty" and st[3] == "empty"
    assert st[0] == "negative" and st[2] == "positive"
    assert "empty" != "negative"


def test_evaluate_sets_counts_and_fractions_sum_to_one():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.5, 0.9, 0.5, 0.2, 0.45])
    r = sc.evaluate_sets(y, p, 0.4)
    assert r["frac_singleton"] + r["frac_uncertain"] + r["frac_empty"] == pytest.approx(1.0)
    # thủ công: q=0.4 ⇒ in0: p<=0.4 → [T,F,F,F,T,F]; in1: p>=0.6 → [F,F,T,F,F,F] ⇒ size=[1,0,1,0,1,0]
    # covered (y=[0,0,1,1,1,0]): [T,F,T,F,F,F] ⇒ 2/6; empty = 3/6
    assert r["coverage"] == pytest.approx(2 / 6)
    assert r["frac_empty"] == pytest.approx(3 / 6)
    assert r["frac_singleton"] == pytest.approx(3 / 6)
    assert r["n_class_positive"] == 3 and r["n_class_negative"] == 3


def test_coverage_on_independent_test_close_to_target_on_synthetic():
    """Với dữ liệu exchangeable, trung bình coverage trên test ≥ 1-alpha - sai số Monte Carlo nhỏ."""
    rng = np.random.RandomState(0)
    covs = []
    for _ in range(300):
        n_cal, n_te = 400, 400
        def draw(n):
            y = (rng.rand(n) < 0.3).astype(int)
            z = rng.randn(n) + 1.2 * y
            return y, 1 / (1 + np.exp(-(z - 0.6)))
        yc, pc = draw(n_cal); yt, pt = draw(n_te)
        q = sc.finite_sample_qhat(sc.conformal_scores(yc, pc), 0.1)
        covs.append(sc.evaluate_sets(yt, pt, q)["coverage"])
    assert np.mean(covs) >= 0.9 - 0.005
    assert np.mean(covs) <= 0.9 + 0.02


def test_class_conditional_coverage_can_deviate_under_imbalance():
    """Minh họa: marginal ≈ 90% không bảo đảm coverage theo lớp thiểu số."""
    rng = np.random.RandomState(1)
    def draw(n):
        y = (rng.rand(n) < 0.08).astype(int)
        z = rng.randn(n) * 1.0 + 1.5 * y
        return y, 1 / (1 + np.exp(-(z - 2.2)))
    yc, pc = draw(20000); yt, pt = draw(20000)
    q = sc.finite_sample_qhat(sc.conformal_scores(yc, pc), 0.1)
    r = sc.evaluate_sets(yt, pt, q)
    assert abs(r["coverage"] - 0.9) < 0.02
    assert r["coverage_class_positive"] < r["coverage_class_negative"]


def test_mondrian_restores_class_conditional_coverage():
    rng = np.random.RandomState(1)
    def draw(n):
        y = (rng.rand(n) < 0.08).astype(int)
        z = rng.randn(n) * 1.0 + 1.5 * y
        return y, 1 / (1 + np.exp(-(z - 2.2)))
    yc, pc = draw(20000); yt, pt = draw(20000)
    mq = sc.mondrian_qhats(yc, pc, 0.1)
    rm = sc.evaluate_mondrian_sets(yt, pt, mq[0], mq[1])
    assert rm["coverage_class_positive"] >= 0.88
    assert rm["coverage_class_negative"] >= 0.88
    assert abs(rm["coverage"] - 0.9) < 0.02


def test_end_to_end_artifacts_and_calibration_test_separation(tmp_path):
    """Chạy toàn bộ trên NHANES (nhỏ nhất): file sinh ra, q_hat lưu riêng, index tách biệt, model không refit."""
    meta = sc.run_split_conformal("hypertension_nhanes", algorithm="LogisticRegression", n_repeat_splits=2,
                                  out_dir=str(tmp_path / "exp"), model_dir=str(tmp_path / "mdl"), log=lambda *_: None)
    assert meta["n_train"] + meta["n_calibration"] + meta["n_test"] == 4177
    assert len({meta["index_sha256"][k] for k in ("train", "calibration", "test")}) == 3
    cal = json.load(open(tmp_path / "mdl" / "hypertension_nhanes_calibration.json"))
    assert cal["q_hat"] == pytest.approx(meta["q_hat"])
    assert (tmp_path / "mdl" / "hypertension_nhanes_frozen_model.pkl").exists()
    assert meta["independent_test"]["n"] == meta["n_test"]
    t = meta["independent_test"]
    assert t["frac_singleton"] + t["frac_uncertain"] + t["frac_empty"] == pytest.approx(1.0)
    pred = sc.FrozenConformalPredictor("hypertension_nhanes", model_dir=str(tmp_path / "mdl"))
    import pandas as pd
    from data_pipeline import load_raw, clean, get_feature_frame
    X = get_feature_frame("hypertension_nhanes", clean("hypertension_nhanes", load_raw("hypertension_nhanes")))
    out = pred.predict(X.iloc[[0]])
    assert out["status"] in {"positive", "negative", "uncertain", "empty"}
    assert out["q_hat"] == pytest.approx(meta["q_hat"])


def test_missing_artifact_fails_gracefully(tmp_path):
    with pytest.raises(FileNotFoundError, match="Thiếu artifact"):
        sc.FrozenConformalPredictor("nonexistent_tag", model_dir=str(tmp_path))
