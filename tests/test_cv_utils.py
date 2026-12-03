"""
test_cv_utils.py
=================
Khóa lại hành vi của phương pháp đánh giá MỚI (Stratified 5-Fold CV, Out-Of-
Fold) — thay thế train/test 80/20. Các bài kiểm tra ở đây tập trung vào
những điều kiện QUAN TRỌNG NHẤT để kết quả đáng tin cậy:
  1. Mỗi dòng dữ liệu phải được dự đoán ra out-of-fold (không có ô nào bị bỏ
     sót / không có ô nào bị ghi đè bởi NaN).
  2. Mọi thuật toán trong cùng 1 lần gọi run_multimodel_oof phải dùng CHUNG
     1 cách chia fold (điều kiện bắt buộc để McNemar/DeLong so sánh cặp hợp lệ).
  3. Preprocessor phải được fit lại RIÊNG cho từng fold (không rò rỉ thống
     kê từ fold test vào bước tiền xử lý).
  4. File OOF predictions do train_models.py sinh ra phải đúng cấu trúc mà
     advanced_evaluation.py mong đợi.
"""
import os
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from config import DISEASE_CONFIGS, PROCESSED_DIR, MODELS_DIR
from cv_utils import run_multimodel_oof, run_nested_model_selection, pooled_oof_metrics, fold_summary


def _toy_data(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({
        "num1": rng.normal(size=n),
        "num2": rng.normal(size=n),
    })
    # Nhãn có tín hiệu thật (phụ thuộc num1) để tránh AUC ~ 0.5 gây cảnh báo giả
    y = (X["num1"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y


def _toy_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["num1", "num2"]),
    ])


def test_every_row_gets_oof_prediction():
    """Không dòng nào bị bỏ sót: mọi dòng phải thuộc đúng 1 fold và có xác
    suất out-of-fold hợp lệ (0 <= p <= 1), khác giá trị khởi tạo mặc định 0
    một cách có hệ thống (nếu mọi giá trị đều đúng 0 thì có nghĩa là fold đó
    chưa từng được gán)."""
    X, y = _toy_data(n=200)
    oof_probs, fold_assignment, fold_metrics = run_multimodel_oof(
        X, y, build_preprocessor_fn=_toy_preprocessor,
        make_model_fn=lambda name: LogisticRegression(max_iter=500),
        model_names=["LR"], n_splits=5, random_state=42,
    )
    assert (fold_assignment >= 0).all(), "Có dòng chưa được gán fold nào"
    assert set(np.unique(fold_assignment)) == {0, 1, 2, 3, 4}
    probs = oof_probs["LR"]
    assert len(probs) == len(y)
    assert np.all((probs >= 0) & (probs <= 1))
    # Với tín hiệu rõ ràng, AUC phải cao hơn hẳn ngẫu nhiên
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, probs) > 0.7


def test_multiple_models_share_same_fold_split():
    """Bắt buộc: khi chạy nhiều thuật toán trong CÙNG 1 lệnh gọi
    run_multimodel_oof, chúng phải dùng CHUNG 1 cách chia fold — nếu không,
    McNemar/DeLong sau này sẽ so sánh khập khiễng (không phải so sánh cặp)."""
    X, y = _toy_data(n=200)
    oof_probs, fold_assignment, fold_metrics = run_multimodel_oof(
        X, y, build_preprocessor_fn=_toy_preprocessor,
        make_model_fn=lambda name: LogisticRegression(max_iter=500, C=1.0 if name == "A" else 10.0),
        model_names=["A", "B"], n_splits=5, random_state=7,
    )
    # Cả 2 thuật toán phải có đúng số lượng fold-metrics bằng nhau
    assert len(fold_metrics["A"]) == len(fold_metrics["B"]) == 5
    # n_test của từng fold phải khớp nhau giữa 2 thuật toán (cùng 1 cách chia)
    n_test_a = [f["n_test"] for f in fold_metrics["A"]]
    n_test_b = [f["n_test"] for f in fold_metrics["B"]]
    assert n_test_a == n_test_b


def test_preprocessor_refit_per_fold_not_leaked():
    """Preprocessor phải được TẠO MỚI (chưa fit) mỗi khi build_preprocessor_fn
    được gọi — nếu vô tình dùng lại 1 preprocessor đã fit sẵn trên toàn bộ dữ
    liệu, đây sẽ là lỗi rò rỉ kinh điển. Kiểm tra gián tiếp: build_preprocessor_fn
    phải được gọi ĐÚNG n_splits lần (1 lần/fold), không phải 1 lần duy nhất."""
    call_count = {"n": 0}

    def counting_preprocessor():
        call_count["n"] += 1
        return _toy_preprocessor()

    X, y = _toy_data(n=150)
    run_multimodel_oof(
        X, y, build_preprocessor_fn=counting_preprocessor,
        make_model_fn=lambda name: LogisticRegression(max_iter=500),
        model_names=["LR"], n_splits=5, random_state=1,
    )
    assert call_count["n"] == 5, f"preprocessor phải được fit lại đúng 5 lần (1/fold), nhưng gọi {call_count['n']} lần"


def test_pooled_oof_metrics_matches_manual_computation():
    X, y = _toy_data(n=200)
    oof_probs, _, _ = run_multimodel_oof(
        X, y, build_preprocessor_fn=_toy_preprocessor,
        make_model_fn=lambda name: LogisticRegression(max_iter=500),
        model_names=["LR"], n_splits=5, random_state=3,
    )
    m = pooled_oof_metrics(y.values, oof_probs["LR"])
    from sklearn.metrics import roc_auc_score
    assert abs(m["Pooled OOF ROC-AUC"] - roc_auc_score(y.values, oof_probs["LR"])) < 1e-9
    assert 0 <= m["Test Accuracy"] <= 1
    assert len(m["Confusion Matrix"]) == 2 and len(m["Confusion Matrix"][0]) == 2


def test_fold_summary_keys_match_dashboard_expectations():
    """Tên cột phải khớp CHÍNH XÁC với những gì app/main.py mong đợi đọc từ
    metrics_comparison.csv (bug đã từng xảy ra: lệch giữa snake_case và
    Title Case khiến Dashboard lỗi KeyError)."""
    fake_folds = [{"roc_auc": 0.8, "average_precision": 0.7, "f1": 0.6, "brier_score": 0.1} for _ in range(5)]
    summary = fold_summary(fake_folds)
    expected_keys = {
        "CV ROC-AUC (Mean)", "CV ROC-AUC (Std)",
        "CV Average Precision (Mean)", "CV Average Precision (Std)",
        "CV F1-Score (Mean)", "CV F1-Score (Std)",
        "CV Brier Score (Mean)", "CV Brier Score (Std)",
    }
    assert expected_keys.issubset(summary.keys())


@pytest.mark.parametrize("disease", list(DISEASE_CONFIGS.keys()))
def test_oof_predictions_file_structure(disease):
    """Nếu train_models.py đã chạy cho bệnh này, file OOF phải có đủ cột mà
    advanced_evaluation.load_oof_data() cần: y_true, fold_id, và ít nhất 1
    cột oof_prob_<Model>."""
    path = os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv")
    if not os.path.exists(path):
        pytest.skip(f"Chưa huấn luyện {disease} trong môi trường test này")
    df = pd.read_csv(path, nrows=5)
    assert "y_true" in df.columns
    assert "fold_id" in df.columns
    assert any(c.startswith("oof_prob_") for c in df.columns)


@pytest.mark.parametrize("disease", list(DISEASE_CONFIGS.keys()))
def test_metrics_comparison_has_cv_and_oof_columns(disease):
    path = os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv")
    if not os.path.exists(path):
        pytest.skip(f"Chưa huấn luyện {disease} trong môi trường test này")
    df = pd.read_csv(path)
    assert "Pooled OOF ROC-AUC" in df.columns  # = AUC gộp Out-Of-Fold (đổi tên từ "Test ROC-AUC" cho rõ nghĩa)
    assert "CV ROC-AUC (Mean)" in df.columns
    assert "CV ROC-AUC (Std)" in df.columns


def test_best_model_metadata_documents_cv_method():
    """metadata phải ghi rõ phương pháp đánh giá là CV, để bất kỳ ai đọc lại
    (kể cả hội đồng phản biện) đều biết ngay không còn là chia 80/20."""
    for disease in DISEASE_CONFIGS:
        path = os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json")
        if not os.path.exists(path):
            continue
        import json
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
        assert "evaluation_method" in meta
        assert "Fold" in meta["evaluation_method"]


def test_nested_model_selection_keeps_outer_fold_unseen():
    """Outer validation must be predicted only after model selection happens
    inside the outer-training data."""
    X, y = _toy_data(n=180, seed=7)
    calls = {"pre": 0, "fit": 0}

    def prep():
        calls["pre"] += 1
        return _toy_preprocessor()

    result = run_nested_model_selection(
        X, y, build_preprocessor_fn=prep,
        make_model_fn=lambda name: LogisticRegression(max_iter=500, C=1.0 if name == "A" else 10.0),
        model_names=["A", "B"], outer_splits=3, inner_splits=2, random_state=42,
    )
    p = result["selected_outer_oof_prob"]
    assert len(p) == len(y)
    assert np.isfinite(p).all()
    assert (result["outer_fold_assignment"] >= 0).all()
    assert set(result["selection_counts"]) == {"A", "B"}
    assert sum(result["selection_counts"].values()) == 3
    assert 0.0 <= result["nested_metrics"]["Pooled Nested Outer ROC-AUC"] <= 1.0


def test_nested_selection_records_inner_and_outer_scores():
    X, y = _toy_data(n=180, seed=11)
    result = run_nested_model_selection(
        X, y, build_preprocessor_fn=_toy_preprocessor,
        make_model_fn=lambda name: LogisticRegression(max_iter=500, C=1.0),
        model_names=["LR"], outer_splits=3, inner_splits=2, random_state=1,
    )
    assert len(result["outer_fold_results"]) == 3
    for fold in result["outer_fold_results"]:
        assert fold["selected_model"] == "LR"
        assert "selected_inner_auc" in fold
        assert "outer_auc" in fold
        assert 0.0 <= fold["selected_inner_auc"] <= 1.0
        assert 0.0 <= fold["outer_auc"] <= 1.0


# ---------------------------------------------------------------------------
# Phase 15 — bổ sung test tính toàn vẹn của Nested CV (theo yêu cầu audit)
# ---------------------------------------------------------------------------

class _RecordingPreprocessor:
    """Bọc quanh 1 preprocessor thật để ghi lại index gốc (pandas) của mọi
    tập dữ liệu được dùng để FIT (fit_transform) hoặc chỉ ĐÁNH GIÁ (transform).
    Dùng để kiểm chứng bạch hộp (white-box) rằng outer test fold không bao
    giờ lọt vào bất kỳ lệnh fit nào bên trong outer fold tương ứng."""

    def __init__(self, inner, log):
        self._inner = inner
        self._log = log

    def fit_transform(self, X, y=None):
        self._log.append(("fit", list(X.index)))
        return self._inner.fit_transform(X)

    def transform(self, X):
        self._log.append(("eval", list(X.index)))
        return self._inner.transform(X)


def test_outer_validation_not_used_for_model_selection():
    """Bạch hộp: ghi lại chính xác những index nào được dùng để FIT (inner
    CV + refit trên outer_train) trong mỗi outer fold, rồi đối chiếu với
    outer_test_idx (tái tạo độc lập từ CÙNG StratifiedKFold/random_state mà
    cv_utils.run_nested_model_selection() dùng nội bộ). Nếu có bất kỳ dòng
    nào của outer_test_idx bị dùng để FIT trong outer fold của chính nó —
    đó là leakage và test này phải FAIL."""
    n, outer_splits, inner_splits = 180, 3, 2
    X, y = _toy_data(n=n, seed=21)
    y_arr = y.values

    log = []
    result = run_nested_model_selection(
        X, y,
        build_preprocessor_fn=lambda: _RecordingPreprocessor(_toy_preprocessor(), log),
        make_model_fn=lambda name: LogisticRegression(max_iter=500, C=1.0),
        model_names=["LR"], outer_splits=outer_splits, inner_splits=inner_splits, random_state=3,
    )

    # Tái tạo ĐỘC LẬP outer split — PHẢI khớp outer_fold_assignment nội bộ,
    # nếu không thì test này không còn đại diện cho code thật đang chạy.
    outer_splits_recomputed = list(
        StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=3).split(X, y_arr)
    )
    assert len(outer_splits_recomputed) == outer_splits
    for fold_i, (_, test_idx) in enumerate(outer_splits_recomputed):
        assert set(np.where(result["outer_fold_assignment"] == fold_i)[0]) == set(test_idx), (
            "Outer split tái tạo không khớp code thật — cập nhật lại test theo cv_utils.py"
        )

    # Mỗi outer fold ghi đúng (inner_splits + 1) cặp (fit, eval) theo thứ tự:
    # inner_splits cặp (1 fit_transform + 1 transform mỗi inner fold, DÙNG
    # CHUNG 1 preprocessor cho mọi thuật toán trong fold đó) rồi 1 cặp cuối
    # cho refit trên toàn bộ outer_train / transform outer_test. Log còn có
    # thêm các entries của run_multimodel_oof() (vòng CV toàn bộ dữ liệu để
    # chọn final_candidate_name, chạy SAU vòng lặp outer) — chỉ xét phần đầu
    # log tương ứng với vòng lặp Nested CV.
    pairs_per_fold = inner_splits + 1
    entries_per_fold = pairs_per_fold * 2
    nested_log = log[: outer_splits * entries_per_fold]
    assert len(nested_log) == outer_splits * entries_per_fold

    for fold_i, (train_idx, test_idx) in enumerate(outer_splits_recomputed):
        fold_log = nested_log[fold_i * entries_per_fold: (fold_i + 1) * entries_per_fold]
        fit_indices = set()
        for kind, idx_list in fold_log:
            if kind == "fit":
                fit_indices.update(idx_list)
        # KHÔNG một dòng nào của outer_test_idx (của CHÍNH fold này) được
        # dùng để fit bất kỳ preprocessor/model nào trong fold đó.
        leaked = fit_indices & set(test_idx)
        assert not leaked, (
            f"LEAKAGE phát hiện ở outer fold {fold_i}: {len(leaked)} dòng outer-test "
            "đã bị dùng để fit trong chính fold đó."
        )
        # Mọi index dùng để fit trong fold này phải là tập con của outer_train.
        assert fit_indices.issubset(set(train_idx))


def test_nested_cv_metadata():
    """Nếu 1 bệnh đã được huấn luyện lại bằng pipeline Nested CV hiện tại,
    best_model_metadata.json PHẢI có block "official_performance" (Nested
    Outer OOF, is_official_performance=True) tách biệt rõ với
    "deployment_model_selection" (full-data CV, is_official_performance=
    False) — đúng yêu cầu audit: không được gọi số liệu chọn thuật toán là
    hiệu năng chính thức."""
    import json as _json
    from cv_utils import official_nested_metrics, NestedCVArtifactError

    checked_any = False
    for disease in DISEASE_CONFIGS:
        for suffix in ("", "_screening"):
            path = os.path.join(MODELS_DIR, f"{disease}{suffix}_best_model_metadata.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                meta = _json.load(f)
            if "nested_metrics" not in meta:
                pytest.skip(f"{disease}{suffix}: artifact predate Nested CV pipeline — cần rerun training")
            checked_any = True
            assert "official_performance" in meta
            assert meta["official_performance"]["is_official_performance"] is True
            assert meta["official_performance"]["source"] == "nested_cv_outer_oof"
            assert "deployment_model_selection" in meta
            assert meta["deployment_model_selection"]["is_official_performance"] is False
            # official_nested_metrics() không được raise và phải khớp nested_metrics gốc.
            official = official_nested_metrics(meta)
            assert official["roc_auc"] == pytest.approx(meta["nested_metrics"]["Pooled Nested Outer ROC-AUC"])
    if not checked_any:
        pytest.skip("Chưa có best_model_metadata.json nào được rerun bằng pipeline Nested CV")


def test_nested_cv_predictions():
    """{disease}_oof_predictions.csv, nếu đã được rerun, PHẢI có cột
    nested_selected_prob không NaN, cùng độ dài với y_true, và
    nested_selected_model chỉ chứa tên thuật toán hợp lệ."""
    from config import MODEL_ZOO

    checked_any = False
    for disease in DISEASE_CONFIGS:
        path = os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if "nested_selected_prob" not in df.columns:
            continue
        checked_any = True
        assert df["nested_selected_prob"].notna().all()
        assert len(df["nested_selected_prob"]) == len(df["y_true"])
        assert df["nested_selected_prob"].between(0, 1).all()
        assert set(df["nested_selected_model"].dropna().unique()).issubset(set(MODEL_ZOO))
    if not checked_any:
        pytest.skip("Chưa có {disease}_oof_predictions.csv nào có cột nested_selected_prob")


def test_nested_artifact_consistency():
    """ROC-AUC tính trực tiếp từ nested_selected_prob trong CSV phải khớp
    với nested_metrics["Pooled Nested Outer ROC-AUC"] lưu trong metadata —
    phát hiện trường hợp CSV và JSON bị lệch nhau (vd. rerun 1 phần)."""
    from sklearn.metrics import roc_auc_score
    import json as _json

    checked_any = False
    for disease in DISEASE_CONFIGS:
        csv_path = os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv")
        meta_path = os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json")
        if not (os.path.exists(csv_path) and os.path.exists(meta_path)):
            continue
        df = pd.read_csv(csv_path)
        if "nested_selected_prob" not in df.columns:
            continue
        with open(meta_path, encoding="utf-8") as f:
            meta = _json.load(f)
        if "nested_metrics" not in meta:
            continue
        checked_any = True
        recomputed_auc = roc_auc_score(df["y_true"], df["nested_selected_prob"])
        assert recomputed_auc == pytest.approx(meta["nested_metrics"]["Pooled Nested Outer ROC-AUC"], abs=1e-9)
        assert sum(meta["nested_selection_counts"].values()) == meta["n_splits"]
    if not checked_any:
        pytest.skip("Chưa có cặp CSV/metadata Nested CV nào để đối chiếu")


def test_no_legacy_metric_in_official_benchmark():
    """build_benchmark_table() KHÔNG được lấy số liệu chính thức từ
    meta["metrics"]["Pooled OOF ROC-AUC"] (legacy, full-data CV chọn best-
    of-5) — mỗi entry phải đến từ official_nested_metrics() và tự khai báo
    evaluation_method="Nested CV". Nếu thiếu artifact Nested CV cho bất kỳ
    bệnh nào, hàm PHẢI raise NestedCVArtifactError (fail loudly), KHÔNG
    được âm thầm trả về bảng thiếu/sai."""
    import json as _json
    from cv_utils import NestedCVArtifactError
    from advanced_evaluation import build_benchmark_table

    all_have_nested = all(
        os.path.exists(p := os.path.join(MODELS_DIR, f"{d}_best_model_metadata.json"))
        and "nested_metrics" in _json.load(open(p, encoding="utf-8"))
        for d in DISEASE_CONFIGS
    )
    if not all_have_nested:
        with pytest.raises(NestedCVArtifactError):
            build_benchmark_table()
        pytest.skip("Không phải mọi bệnh đã có artifact Nested CV — đã xác nhận fail loudly, bỏ qua phần còn lại")

    table = build_benchmark_table()
    for disease, entry in table.items():
        with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), encoding="utf-8") as f:
            meta = _json.load(f)
        assert entry["evaluation_method"] == "Nested CV"
        assert entry["is_official_performance"] is True
        assert entry["own_auc"] == pytest.approx(meta["nested_metrics"]["Pooled Nested Outer ROC-AUC"])
        # KHÔNG được tình cờ trùng với số liệu legacy khi 2 số thực sự khác nhau
        # (nếu chúng bằng nhau ở 1 dataset cụ thể thì không kết luận được gì, bỏ qua).
        legacy = meta.get("metrics", {}).get("Pooled OOF ROC-AUC")
        if legacy is not None and legacy != pytest.approx(entry["own_auc"], abs=1e-12):
            assert entry["own_auc"] != pytest.approx(legacy)
