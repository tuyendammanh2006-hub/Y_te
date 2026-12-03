"""
explain.py
==========
Module "Explainable AI" (Mục 6.4 đề cương): wrapper SHAP dùng chung cho mọi
bệnh và mọi loại mô hình tốt nhất (cây quyết định hoặc tuyến tính).
"""
import numpy as np
EVIDENCE_LIMITS = (
    "SHAP mô tả mô hình dùng đặc trưng nào để cho ra dự đoán (đóng góp của đặc trưng vào đầu ra mô hình), KHÔNG phải quan hệ nhân quả giữa đặc trưng và bệnh trong cơ thể; đặc trưng tương quan có thể chia sẻ/chuyển đóng góp cho nhau."
)

import shap


def get_shap_explainer(model, X_background: np.ndarray):
    """Tự chọn loại SHAP Explainer phù hợp với loại mô hình tốt nhất."""
    model_type = type(model).__name__
    if model_type in ("XGBClassifier", "LGBMClassifier", "CatBoostClassifier",
                       "RandomForestClassifier", "DecisionTreeClassifier"):
        return shap.TreeExplainer(model)
    # Logistic Regression và các mô hình tuyến tính khác
    return shap.LinearExplainer(model, X_background) if model_type == "LogisticRegression" \
        else shap.Explainer(model, X_background)


def shap_values_for_instance(explainer, X_instance: np.ndarray):
    sv = explainer(X_instance)
    return sv


def shap_interaction_summary(model, X_background: np.ndarray, feature_names, max_display=8, sample_size=200, random_state=42):
    """SHAP Interaction Values: đi xa hơn "đặc trưng nào quan trọng" (SHAP
    summary thông thường) để trả lời "đặc trưng A ảnh hưởng nguy cơ khác nhau
    thế nào tùy theo giá trị của đặc trưng B?" (vd. BMI × Tuổi).

    Chỉ hỗ trợ ổn định qua shap.TreeExplainer cho các mô hình cây dựa trên
    scikit-learn/XGBoost/LightGBM. CatBoost không được hỗ trợ ổn định bởi
    TreeExplainer.shap_interaction_values ở phiên bản shap hiện tại nên hàm
    này trả về None cho trường hợp đó (được xử lý ở phía gọi).

    LƯU Ý: lấy MẪU NGẪU NHIÊN (random_state cố định để tái lập được), KHÔNG
    lấy "sample_size dòng đầu tiên" — dữ liệu gốc có thể được sắp xếp theo
    thứ tự nào đó (id, ngày thu thập...), lấy nguyên khối đầu dễ làm lệch tỉ
    lệ nhãn/nhóm so với toàn bộ dữ liệu.

    Trả về:
      - matrix: ma trận (F, F) trung bình |giá trị tương tác| trên mẫu
      - top_pairs: danh sách (feature_i, feature_j, giá trị) sắp xếp giảm dần
    """
    model_type = type(model).__name__
    if model_type not in ("XGBClassifier", "LGBMClassifier", "RandomForestClassifier", "DecisionTreeClassifier"):
        return None

    explainer = shap.TreeExplainer(model)
    if len(X_background) > sample_size:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X_background), size=sample_size, replace=False)
        X_sample = X_background[idx]
    else:
        X_sample = X_background

    try:
        interaction_values = explainer.shap_interaction_values(X_sample)
    except Exception:
        return None

    if isinstance(interaction_values, list):  # một số phiên bản trả list theo lớp (binary: lấy lớp dương)
        interaction_values = interaction_values[1] if len(interaction_values) > 1 else interaction_values[0]

    mean_abs_interaction = np.mean(np.abs(interaction_values), axis=0)  # (F, F)
    F = mean_abs_interaction.shape[0]

    pairs = []
    for i in range(F):
        for j in range(i + 1, F):
            pairs.append((feature_names[i], feature_names[j], float(mean_abs_interaction[i, j])))
    pairs.sort(key=lambda t: t[2], reverse=True)

    return {
        "feature_names": list(feature_names),
        "matrix": mean_abs_interaction.tolist(),
        "top_pairs": pairs[:max_display],
    }
