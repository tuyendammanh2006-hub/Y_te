"""
embedding_evaluation.py — Phase 8 (revision V2): đánh giá AutoEncoder embedding MÀ KHÔNG khẳng định ý nghĩa sinh học.
Đo: (1) reconstruction MSE trên tập GIỮ LẠI so với PCA cùng số chiều; (2) độ ổn định láng giềng giữa các seed
(Jaccard top-k); (3) độ nhạy với lựa chọn scaler (Standard vs MinMax); (4) tỉ lệ láng giềng cùng nhãn so với tỉ lệ nền,
đối chiếu với kNN trên không gian đầu vào. Preprocessor chỉ fit trên train. Kết quả chỉ nói về tính chất toán học của embedding.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR, AUTOENCODER_HIDDEN_LAYERS
from data_pipeline import load_raw, clean, build_preprocessor, get_feature_frame, get_label
from embedding import _encoder_forward

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "embedding_evaluation")
K = 10


def _ae(X, seed):
    ae = MLPRegressor(hidden_layer_sizes=AUTOENCODER_HIDDEN_LAYERS, activation="relu", solver="adam", alpha=1e-4,
                      max_iter=200, early_stopping=True, n_iter_no_change=10, random_state=seed)
    ae.fit(X, X)
    return ae


def _neighbors(E, n_query, k=K):
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(E)
    idx = nn.kneighbors(E[:n_query], return_distance=False)[:, 1:]
    return idx


def _jaccard(a, b):
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)]))


def _label_agree(idx, y, n_query):
    return float(np.mean(y[idx] == y[:n_query, None]))


def analyze(disease, n=8000, seeds=(0, 1, 2)):
    df = clean(disease, load_raw(disease))
    if len(df) > n:
        df = df.sample(n, random_state=0)
    df = df.reset_index(drop=True)
    X, y = get_feature_frame(disease, df), get_label(disease, df).values.astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    pp = build_preprocessor(disease)
    A = pp.fit_transform(Xtr); B = pp.transform(Xte)
    A = np.asarray(A.toarray() if hasattr(A, "toarray") else A, dtype=np.float32)
    B = np.asarray(B.toarray() if hasattr(B, "toarray") else B, dtype=np.float32)
    nq = min(500, len(B))
    res = {"disease": disease, "n_train": int(len(A)), "n_test": int(len(B)), "n_input_features": int(A.shape[1]),
           "architecture": str(AUTOENCODER_HIDDEN_LAYERS), "k": K, "seeds": list(seeds),
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    aes = [_ae(A, s) for s in seeds]
    mse = [float(np.mean((ae.predict(B) - B) ** 2)) for ae in aes]
    pca = PCA(n_components=min(8, A.shape[1]), random_state=0).fit(A)
    pca_mse = float(np.mean((pca.inverse_transform(pca.transform(B)) - B) ** 2))
    res["reconstruction"] = {"ae_heldout_mse_by_seed": mse, "ae_heldout_mse_mean": float(np.mean(mse)),
                             "pca_same_dim_heldout_mse": pca_mse, "mean_predictor_mse": float(np.mean((B - A.mean(0)) ** 2)),
                             "note": "AE nên ≤ PCA tuyến tính cùng số chiều để có giá trị phi tuyến; so sánh trên tập giữ lại."}
    embs = [_encoder_forward(ae, B) for ae in aes]
    nbrs = [_neighbors(E, nq) for E in embs]
    pairs = [(i, j) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
    res["neighbor_stability_across_seeds_jaccard"] = float(np.mean([_jaccard(nbrs[i], nbrs[j]) for i, j in pairs]))
    res["random_neighbor_jaccard_expected"] = float((K / len(B)) / (2 - K / len(B)))
    in_nb = _neighbors(B, nq)
    res["neighbor_overlap_with_input_space_knn_jaccard"] = float(np.mean([_jaccard(nbrs[i], in_nb) for i in range(len(seeds))]))
    # scaler sensitivity: Standard (mặc định) vs MinMax trên cùng đầu vào đã chuẩn hoá
    mm = MinMaxScaler().fit(A)
    ae_mm = _ae(mm.transform(A).astype(np.float32), seeds[0])
    E_mm = _encoder_forward(ae_mm, mm.transform(B).astype(np.float32))
    res["scaler_sensitivity_jaccard_standard_vs_minmax"] = _jaccard(nbrs[0], _neighbors(E_mm, nq))
    # tỉ lệ láng giềng cùng nhãn (không phải bằng chứng sinh học)
    base = float(yte.mean() ** 2 + (1 - yte.mean()) ** 2)
    res["label_agreement"] = {"base_rate_expected_random": base,
                              "ae_embedding": float(np.mean([_label_agree(nb, yte, nq) for nb in nbrs])),
                              "input_space_knn": _label_agree(in_nb, yte, nq),
                              "pca8_knn": _label_agree(_neighbors(pca.transform(B), nq), yte, nq)}
    res["limits"] = ["Không khẳng định embedding phản ánh cấu trúc sinh học; chỉ đo tính chất toán học.",
                     "Mẫu con (tối đa 8000 hàng), 3 seed; kết quả mang tính mô tả.",
                     "Láng giềng cùng nhãn cao có thể chỉ do tín hiệu của vài biến mạnh (vd. tuổi, huyết áp)."]
    return res


def run_all(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    for d in ["hypertension_nhanes", "cardio", "diabetes", "hypertension"]:
        log(f"[embedding] {d}")
        with open(os.path.join(out_dir, f"{d}_embedding_evaluation.json"), "w", encoding="utf-8") as f:
            json.dump(analyze(d), f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    run_all(log=lambda m: print(m, flush=True))
