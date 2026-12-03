"""Test thí nghiệm Controlled Label Noise (Phase 8.3 / Phase 10)."""
import numpy as np
import pytest
import label_noise_experiment as ln


@pytest.fixture
def y():
    return (np.random.RandomState(0).rand(20000) < 0.3).astype(int)


def test_zero_noise_changes_nothing(y):
    for t in ln.NOISE_TYPES:
        yn, fl = ln.inject_noise(y, t, 0.0, np.random.RandomState(1), boundary_w=np.ones(len(y)))
        assert np.array_equal(yn, y) and fl.sum() == 0


def test_original_labels_never_modified(y):
    y0 = y.copy()
    ln.inject_noise(y, "symmetric", 0.3, np.random.RandomState(2))
    assert np.array_equal(y, y0)


def test_symmetric_rate_and_mask_consistency(y):
    yn, fl = ln.inject_noise(y, "symmetric", 0.2, np.random.RandomState(3))
    assert abs(fl.mean() - 0.2) < 0.01
    assert np.array_equal(yn != y, fl)


def test_random_flip_exact_count(y):
    yn, fl = ln.inject_noise(y, "random_flip", 0.1, np.random.RandomState(4))
    assert fl.sum() == round(0.1 * len(y))
    assert np.array_equal(yn != y, fl)


def test_class_dependent_asymmetry(y):
    yn, fl = ln.inject_noise(y, "class_dependent", 0.4, np.random.RandomState(5))
    r1, r0 = fl[y == 1].mean(), fl[y == 0].mean()
    assert abs(r1 - 0.4) < 0.02 and abs(r0 - 0.1) < 0.01


def test_feature_dependent_concentrates_on_boundary(y):
    w = np.random.RandomState(6).rand(len(y))
    yn, fl = ln.inject_noise(y, "feature_dependent", 0.2, np.random.RandomState(7), boundary_w=w)
    assert abs(fl.mean() - 0.2) < 0.02
    assert fl[w > 0.8].mean() > fl[w < 0.2].mean() * 3
    with pytest.raises(ValueError):
        ln.inject_noise(y, "feature_dependent", 0.2, np.random.RandomState(7))


def test_invalid_args(y):
    with pytest.raises(ValueError):
        ln.inject_noise(y, "symmetric", 0.5, np.random.RandomState(0))
    with pytest.raises(ValueError):
        ln.inject_noise(y, "unknown", 0.1, np.random.RandomState(0))


def test_reproducible_with_same_seed(y):
    a = ln.inject_noise(y, "symmetric", 0.3, np.random.RandomState(9))[0]
    b = ln.inject_noise(y, "symmetric", 0.3, np.random.RandomState(9))[0]
    assert np.array_equal(a, b)


def test_confusion_metrics_known_values():
    fl = np.array([1, 1, 0, 0, 0, 0], bool)
    fg = np.array([1, 0, 1, 0, 0, 0], bool)
    m = ln.confusion_metrics(fl, fg, score=np.array([.9, .4, .8, .1, .2, .3]))
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 3, 1)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.75) and m["fpr"] == pytest.approx(0.25)
    assert m["fnr"] == pytest.approx(0.5) and m["f1"] == pytest.approx(0.5)
    # không có nhiễu ⇒ recall/auc = nan, không lỗi
    m0 = ln.confusion_metrics(np.zeros(6, bool), fg, score=np.arange(6))
    assert np.isnan(m0["recall"]) and np.isnan(m0["roc_auc"]) and m0["fpr"] > 0


def test_instance_detector_finds_flipped_labels_on_separable_data():
    rng = np.random.RandomState(0)
    n = 4000
    y = (rng.rand(n) < 0.5).astype(int)
    Z = rng.randn(n, 2) + 3 * y[:, None]
    yn, fl = ln.inject_noise(y, "symmetric", 0.1, np.random.RandomState(1))
    flagged, score = ln.instance_level_detector(Z, yn, seed=0)
    m = ln.confusion_metrics(fl, flagged, score)
    assert m["recall"] > 0.8 and m["roc_auc"] > 0.9


def test_cleanlab_baseline_finds_flipped_labels_on_separable_data():
    rng = np.random.RandomState(0)
    n = 4000
    y = (rng.rand(n) < 0.5).astype(int)
    Z = rng.randn(n, 2) + 3 * y[:, None]
    yn, fl = ln.inject_noise(y, "symmetric", 0.1, np.random.RandomState(1))
    flagged, score = ln.cleanlab_detector(Z, yn, seed=0)
    m = ln.confusion_metrics(fl, flagged, score)
    assert m["recall"] > 0.8 and m["roc_auc"] > 0.9 and m["precision"] > 0.5


def test_end_to_end_small_run_does_not_touch_data(tmp_path):
    s = ln.run_experiment(datasets=["hypertension_nhanes"], levels=[0.0, 0.4], noise_types=["symmetric"],
                          n_seeds=2, n_seeds_health=1, n_seeds_model=1, out_dir=str(tmp_path), with_model=False,
                          log=lambda *_: None)
    assert (tmp_path / "results.csv").exists() and (tmp_path / "summary.json").exists()
    assert (tmp_path / "configuration.json").exists()
    rows = {r["noise_level"]: r for r in s["dataset_level_detection"]}
    assert rows[0.0]["ds_flag_rate"] == 0.0        # dữ liệu sạch không bị gắn cờ
    assert rows[0.4]["ds_flag_rate"] == 1.0        # 40% nhiễu đối xứng ⇒ bị gắn cờ trên NHANES
    assert len(s["cleanlab_detection"]) == 2
    assert len(s["detector_comparison"]) == 2
