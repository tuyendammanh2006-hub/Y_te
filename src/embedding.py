"""
embedding.py
============
Module "Patient Embedding" theo hướng Hybrid ML + Deep Learning được bổ sung
vào đề cương: Machine Learning (XGBoost/CatBoost/LightGBM) vẫn là mô hình dự
đoán chính; Deep Learning (AutoEncoder) chỉ được dùng ở đúng vị trí nó mang
lại giá trị riêng biệt - học biểu diễn (embedding) phục vụ tìm bệnh nhân tương
tự, KHÔNG dùng để thay thế mô hình dự đoán rủi ro.

GHI CHÚ KỸ THUẬT QUAN TRỌNG (đọc trước khi bảo vệ):
Môi trường sandbox dùng để dựng lại đồ án này không cho phép cài PyTorch
(giới hạn dung lượng đĩa/mạng). AutoEncoder ở đây được cài đặt bằng
sklearn.neural_network.MLPRegressor (kiến trúc 32-8-32, nghĩa là encoder nén
đặc trưng đầu vào xuống 8 chiều rồi decoder cố gắng khôi phục lại) và embedding
được trích xuất bằng cách tự lan truyền tiến (forward-pass) thủ công qua đúng
nửa "encoder" của mạng, dùng lại chính trọng số (coefs_, intercepts_) mà
MLPRegressor đã học được. Đây VẪN LÀ một AutoEncoder Deep Learning thật (mạng
nơ-ron nhiều lớp ẩn, học phi tuyến qua backpropagation) - chỉ khác thư viện
triển khai so với PyTorch/TabTransformer được đề xuất ban đầu. Nếu bạn chạy
lại trên máy cá nhân có GPU/đủ dung lượng, có thể thay thế bằng phiên bản
PyTorch (kiến trúc tương đương) mà không cần đổi bất kỳ phần nào khác của hệ
thống - hàm get_embeddings() ở dưới là ranh giới (interface) duy nhất mà phần
còn lại của hệ thống phụ thuộc vào.
"""

import os
import json
import numpy as np
EVIDENCE_LIMITS = (
    "Embedding AutoEncoder (MLP 32-8-32) chỉ là phép nén đặc trưng; chưa có nghiên cứu kiểm chứng rằng nó phản ánh cấu trúc sinh học. Đánh giá thực nghiệm (reports/experiments/embedding_evaluation/): láng giềng chỉ ổn định ở mức vừa giữa các seed và nhạy với lựa chọn scaler; độ nhất quán nhãn của láng giềng xấp xỉ kNN trên không gian đầu vào. 'Bệnh nhân tương tự' chỉ là tương tự về đặc trưng đầu vào."
)

import pandas as pd
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors

from config import DISEASE_CONFIGS, MODELS_DIR, EMBEDDINGS_DIR, PROCESSED_DIR, RANDOM_STATE, AUTOENCODER_HIDDEN_LAYERS
from data_pipeline import build_preprocessor, get_feature_frame


def _relu(x):
    return np.maximum(0, x)


def _encoder_forward(mlp: MLPRegressor, X: np.ndarray) -> np.ndarray:
    """Lan truyền tiến thủ công chỉ qua phần ENCODER (từ input -> lớp bottleneck
    ở giữa mạng), dùng lại trọng số đã huấn luyện của MLPRegressor.
    hidden_layer_sizes = (32, 8, 32) => coefs_[0]: in->32, coefs_[1]: 32->8 (bottleneck)
    """
    a = X
    # Lớp ẩn thứ nhất (32) - ReLU
    a = _relu(a @ mlp.coefs_[0] + mlp.intercepts_[0])
    # Lớp bottleneck (8) - đây chính là embedding, giữ tuyến tính để bảo toàn thông tin liên tục
    z = a @ mlp.coefs_[1] + mlp.intercepts_[1]
    return z


def train_embedding(disease: str, sample_size: int = 20000):
    """Huấn luyện AutoEncoder cho 1 bệnh, lưu model + embeddings + NN index."""
    cfg = DISEASE_CONFIGS[disease]
    df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_full_cleaned.csv"))

    # Giới hạn số mẫu để việc huấn luyện AutoEncoder + xây chỉ mục Similarity
    # khả thi về mặt thời gian (đề cương ghi rõ đây là mô-đun "Mở rộng").
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    preprocessor = build_preprocessor(disease)
    X = get_feature_frame(disease, df)
    X_t = preprocessor.fit_transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    X_t = np.asarray(X_t, dtype=np.float32)

    ae = MLPRegressor(
        hidden_layer_sizes=AUTOENCODER_HIDDEN_LAYERS,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=RANDOM_STATE,
    )
    ae.fit(X_t, X_t)  # AutoEncoder: học tái tạo lại chính đầu vào

    embeddings = _encoder_forward(ae, X_t)
    reconstruction = ae.predict(X_t)
    recon_mse = float(np.mean((reconstruction - X_t) ** 2))

    nn_index = NearestNeighbors(n_neighbors=11, metric="cosine")
    nn_index.fit(embeddings)

    joblib.dump(ae, os.path.join(EMBEDDINGS_DIR, f"{disease}_autoencoder.pkl"))
    joblib.dump(preprocessor, os.path.join(EMBEDDINGS_DIR, f"{disease}_embed_preprocessor.pkl"))
    joblib.dump(nn_index, os.path.join(EMBEDDINGS_DIR, f"{disease}_nn_index.pkl"))
    np.save(os.path.join(EMBEDDINGS_DIR, f"{disease}_embeddings.npy"), embeddings)
    df.to_csv(os.path.join(EMBEDDINGS_DIR, f"{disease}_embedding_source.csv"), index=False)

    meta = {
        "disease": disease,
        "architecture": f"MLP-AutoEncoder {AUTOENCODER_HIDDEN_LAYERS}",
        "n_samples": len(df),
        "n_input_features": int(X_t.shape[1]),
        "embedding_dim": int(embeddings.shape[1]),
        "reconstruction_mse": recon_mse,
        "loss_curve": [float(x) for x in ae.loss_curve_],
        "n_iterations": ae.n_iter_,
    }
    with open(os.path.join(EMBEDDINGS_DIR, f"{disease}_embedding_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[{disease}] embedding {embeddings.shape}, recon MSE={recon_mse:.4f}, iters={ae.n_iter_}")
    return meta


def load_embedding_assets(disease: str):
    ae = joblib.load(os.path.join(EMBEDDINGS_DIR, f"{disease}_autoencoder.pkl"))
    prep = joblib.load(os.path.join(EMBEDDINGS_DIR, f"{disease}_embed_preprocessor.pkl"))
    nn_index = joblib.load(os.path.join(EMBEDDINGS_DIR, f"{disease}_nn_index.pkl"))
    embeddings = np.load(os.path.join(EMBEDDINGS_DIR, f"{disease}_embeddings.npy"))
    source_df = pd.read_csv(os.path.join(EMBEDDINGS_DIR, f"{disease}_embedding_source.csv"))
    with open(os.path.join(EMBEDDINGS_DIR, f"{disease}_embedding_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return ae, prep, nn_index, embeddings, source_df, meta


def get_embedding_for_patient(disease: str, patient_dict: dict) -> np.ndarray:
    ae, prep, _, _, _, _ = load_embedding_assets(disease)
    cfg = DISEASE_CONFIGS[disease]
    cols = cfg["numeric_features"] + cfg["categorical_features"]
    row = pd.DataFrame([{c: patient_dict.get(c) for c in cols}])
    X_t = prep.transform(row)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    return _encoder_forward(ae, np.asarray(X_t, dtype=np.float32))[0]


def find_similar_patients(disease: str, patient_dict: dict, k: int = 10) -> pd.DataFrame:
    ae, prep, nn_index, embeddings, source_df, meta = load_embedding_assets(disease)
    cfg = DISEASE_CONFIGS[disease]
    cols = cfg["numeric_features"] + cfg["categorical_features"]
    row = pd.DataFrame([{c: patient_dict.get(c) for c in cols}])
    X_t = prep.transform(row)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    query_emb = _encoder_forward(ae, np.asarray(X_t, dtype=np.float32))

    n_neighbors = min(k, len(source_df))
    dist, idx = nn_index.kneighbors(query_emb, n_neighbors=n_neighbors)
    result = source_df.iloc[idx[0]].copy()
    result["similarity_score"] = 1 - dist[0]  # cosine distance -> similarity
    return result.reset_index(drop=True)


if __name__ == "__main__":
    for d in DISEASE_CONFIGS:
        train_embedding(d)
