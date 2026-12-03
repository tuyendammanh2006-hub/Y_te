"""
data_pipeline.py
=================
Adaptive Data Pipeline dùng chung cho 3 bài toán (Mục 5.1 đề cương).
Chỉ có MỘT bộ hàm xử lý; hành vi khác nhau giữa các bệnh hoàn toàn được
điều khiển bởi config.py (config-driven), không hard-code theo từng bệnh.
"""

import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from config import DISEASE_CONFIGS, RAW_DIR, PROCESSED_DIR


def load_raw(disease: str) -> pd.DataFrame:
    cfg = DISEASE_CONFIGS[disease]
    path = os.path.join(RAW_DIR, cfg["raw_file"])
    df = pd.read_csv(path)
    return df


def _clean_nhanes_cdc_2009_2012(df: pd.DataFrame, policy: str, cfg: dict) -> pd.DataFrame:
    """Prepare user-supplied merged NHANES 2009-2012 CDC extract.

    Endpoint is single-exam elevated BP, NOT confirmed clinical hypertension.
    CDC BPX specifications allow DBP=0; valid pairs require SBP>DBP, SBP<=300,
    even-numbered measurements and paired non-missing SBP/DBP.
    legacy_v2 includes >=1 valid paired reading; strict_v3 requires >=2.
    This policy contrast is new-source sensitivity analysis, not historical
    reproduction of the obsolete R-package NHANES resample.
    """
    required = ["SEQN", "SDDSRVYR", "RIDSTATR", "RIDAGEYR", "WTMEC2YR", "WTMEC4YR",
                "SDMVSTRA", "SDMVPSU", "Cycle", "RIAGENDR", "RIDRETH1",
                "BMXBMI", "BMXWAIST", "BPXPLS", "INDFMPIR"]
    required += [c for i in range(1, 5) for c in (f"BPXSY{i}", f"BPXDI{i}")]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"NHANES CDC extract thiếu cột bắt buộc: {missing}")
    out = df.copy()
    if out["SEQN"].isna().any() or out["SEQN"].duplicated().any():
        raise ValueError("SEQN thiếu hoặc trùng; không tự ý chọn bản ghi đầu tiên")
    # Verify cycle labels rather than infer them silently.
    expected = {6: "2009-2010", 7: "2011-2012"}
    mapped = out["SDDSRVYR"].map(expected)
    if mapped.isna().any() or not mapped.eq(out["Cycle"].astype(str)).all():
        raise ValueError("Cycle không khớp SDDSRVYR 6/7")
    weight_error = (out["WTMEC4YR"] - out["WTMEC2YR"] / 2.0).abs()
    if weight_error.max(skipna=True) > 1e-6:
        raise ValueError("WTMEC4YR không bằng WTMEC2YR/2 cho chu kỳ 2009-2012")
    if (out["WTMEC4YR"] < 0).any():
        raise ValueError("WTMEC4YR âm")

    # Adult MEC domain with positive combined MEC examination weight.
    out = out[(out["RIDAGEYR"] >= 18) & (out["RIDSTATR"] == 2) & (out["WTMEC4YR"] > 0)].copy()
    valid_count = np.zeros(len(out), dtype=int)
    sbp_values, dbp_values = [], []
    invalid_pair_counts = np.zeros(len(out), dtype=int)
    unpaired_counts = np.zeros(len(out), dtype=int)
    for i in range(1, 5):
        sbp_col, dbp_col = f"BPXSY{i}", f"BPXDI{i}"
        sbp, dbp = out[sbp_col], out[dbp_col]
        paired = sbp.notna() & dbp.notna()
        unpaired_counts += (sbp.notna() ^ dbp.notna()).to_numpy(dtype=int)
        # CDC BPX data processing: SBP<=300, SBP>DBP, both even; DBP=0 is valid.
        valid = paired & (sbp <= 300) & (sbp > dbp) & (dbp >= 0) & ((sbp % 2) == 0) & ((dbp % 2) == 0)
        invalid_pair_counts += (paired & ~valid).to_numpy(dtype=int)
        sbp_values.append(sbp.where(valid))
        dbp_values.append(dbp.where(valid))
        valid_count += valid.to_numpy(dtype=int)
    S = pd.concat(sbp_values, axis=1)
    D = pd.concat(dbp_values, axis=1)
    out["BPXSY_n_valid"] = valid_count
    out["BPXSY_invalid_pair_count"] = invalid_pair_counts
    out["BPXSY_unpaired_count"] = unpaired_counts
    out["BPXSY_mean"] = S.mean(axis=1, skipna=True)
    out["BPXDI_mean"] = D.mean(axis=1, skipna=True)
    min_readings = 1 if policy == "legacy_v2" else int(cfg.get("minimum_valid_bp_readings", 2))
    out = out[out["BPXSY_n_valid"] >= min_readings].copy()
    out[cfg["target"]] = ((out["BPXSY_mean"] >= 130) | (out["BPXDI_mean"] >= 80)).astype(int)
    # Do not drop incomplete predictors here. Imputation occurs inside each CV fold.
    out["_label"] = out[cfg["target"]].astype(int)
    out["shared_age"] = out["RIDAGEYR"]
    out["shared_bmi"] = out["BMXBMI"]
    out["shared_systolic_bp"] = out["BPXSY_mean"]
    out["shared_diastolic_bp"] = out["BPXDI_mean"]
    out["shared_disease"] = "hypertension_nhanes_cdc"
    out["shared_label"] = out["_label"]
    return out.reset_index(drop=True)


def clean(disease: str, df: pd.DataFrame, policy: str = "legacy_v2") -> pd.DataFrame:
    """Làm sạch dữ liệu theo chính sách có phiên bản.

    policy="legacy_v2" giữ nguyên hành vi đã sinh ra các artifact kết quả V2,
    nhằm tái lập các bảng số liệu lịch sử.

    policy="strict_v3" áp dụng hai hiệu chỉnh dữ liệu có bằng chứng:
      1) Diabetes: không chặn tuổi dưới 1 thành 1. Dataset có 911 quan sát
         tuổi <1 ở raw; phép clip cũ làm 11 hàng khác nhau trở thành bản ghi
         trùng sau biến đổi. Không tự ý biến đổi tuổi nguồn.
      2) NHANES package legacy: giữ nguyên lịch sử xử lý cũ để tái lập artifact.
         KHÔNG áp dụng quy tắc DBP>0 cho CDC BPX: codebook cho phép DBP=0.

    Các artifact model_metrics/conformal hiện có được tạo bằng legacy_v2.
    Kết quả strict_v3 phải được huấn luyện và kiểm chứng lại trước khi thay thế.
    """
    if policy not in {"legacy_v2", "strict_v3"}:
        raise ValueError("policy phải là 'legacy_v2' hoặc 'strict_v3'")
    cfg = DISEASE_CONFIGS[disease]
    df = df.copy()
    if disease == "hypertension_nhanes_cdc":
        return _clean_nhanes_cdc_2009_2012(df, policy, cfg)

    # Loại cột định danh (id) nếu có
    for c in cfg.get("id_like", []):
        if c in df.columns:
            df = df.drop(columns=[c])

    # Loại trùng lặp
    df = df.drop_duplicates()

    if disease == "cardio":
        # age đang tính theo ngày -> quy đổi ra năm
        df["age_years"] = (df["age"] / 365.25).round(1)
        df["bmi"] = df["weight"] / ((df["height"] / 100) ** 2)
        # Loại các giá trị sinh lý phi thực tế (huyết áp âm/quá lớn, chiều cao/cân nặng bất thường)
        df = df[(df["ap_hi"] > 0) & (df["ap_lo"] > 0) & (df["ap_hi"] < 250) & (df["ap_lo"] < 200)]
        df = df[(df["height"] >= 120) & (df["height"] <= 210)]
        df = df[(df["weight"] >= 30) & (df["weight"] <= 200)]
        df = df[df["ap_hi"] >= df["ap_lo"]]

    if disease == "diabetes":
        df = df[df["gender"] != "Other"]
        if policy == "legacy_v2":
            # Giữ nguyên để tái lập artifact V2. Đây không phải phép biến đổi
            # được khuyến nghị cho nghiên cứu tiếp theo vì nó tạo age=1 giả.
            df["age"] = df["age"].clip(lower=1)
        # strict_v3: giữ nguyên age nguồn, kể cả giá trị <1 năm.

    if disease == "hypertension":
        # Không có giá trị thiếu theo khảo sát ban đầu, nhưng vẫn xử lý phòng hờ
        pass

    if disease == "hypertension_nhanes":
        # Chỉ lấy người trưởng thành (chẩn đoán tăng huyết áp ở trẻ em định nghĩa khác)
        df = df[df["Age"] >= 18]
        # NHANES gộp nhiều chu kỳ khảo sát -> một số ID xuất hiện lặp lại; giữ bản ghi đầu tiên
        df = df.drop_duplicates(subset="ID", keep="first")
        df = df.drop(columns=["ID"])
        # Cần có huyết áp đo được để suy ra nhãn
        df = df.dropna(subset=["BPSysAve", "BPDiaAve"])
        if policy == "strict_v3":
            # Tránh gán nhãn âm cho các bản ghi có giá trị đo huyết áp bằng
            # hoặc dưới 0 (mã thiếu/giá trị phi sinh lý); không sửa giá trị gốc.
            df = df[(df["BPSysAve"] > 0) & (df["BPDiaAve"] > 0)]
        # Suy nhãn Tăng huyết áp theo đúng tiêu chuẩn lâm sàng ACC/AHA 2017:
        # Systolic >= 130 mmHg HOẶC Diastolic >= 80 mmHg
        df["Hypertension"] = ((df["BPSysAve"] >= 130) | (df["BPDiaAve"] >= 80)).astype(int)
        # Loại bỏ thiếu dữ liệu ở đúng các đặc trưng sẽ dùng làm đầu vào mô hình
        # (complete-case, giữ bộ dữ liệu sạch và đơn giản để đối chứng)
        model_cols = cfg["numeric_features"] + cfg["categorical_features"]
        df = df.dropna(subset=model_cols)

    # LƯU Ý: KHÔNG impute (median/mode) ở bước clean() này. Nếu tính median
    # trên toàn bộ dữ liệu ở đây rồi mới chia CV/train-test, thống kê đó đã
    # "nhìn thấy" cả các dòng sẽ rơi vào fold test/validation -> rò rỉ dữ
    # liệu (data leakage), dù rất tinh vi vì không lộ ra ở AUC một cách rõ
    # ràng. Việc điền missing values (numeric: median, categorical:
    # most_frequent) được thực hiện HOÀN TOÀN bên trong SimpleImputer của
    # ColumnTransformer ở build_preprocessor(), và preprocessor đó luôn được
    # fit lại từ đầu chỉ trên phần train của mỗi fold (xem cv_utils.py).
    # Các giá trị thiếu (nếu có) được giữ nguyên là NaN cho tới bước đó.

    # Với strict_v3, kiểm tra trùng lần hai sau các biến đổi (đặc biệt các
    # phép biến đổi có thể làm hai hàng khác nhau trở nên giống nhau).
    # legacy_v2 không thay đổi thứ tự xử lý để bảo toàn tính tái lập lịch sử.
    if policy == "strict_v3":
        df = df.drop_duplicates()

    # Cột nhãn -> nhị phân 0/1
    target = cfg["target"]
    pos = cfg["positive_label"]
    df["_label"] = (df[target] == pos).astype(int)

    # Cột chia sẻ dùng cho comorbidity (đưa về cùng đơn vị: tuổi (năm), BMI, glucose (mg/dL~), HA tâm thu/trương)
    smap = cfg["shared_map"]
    if "age_years" in smap and smap["age_years"] in df.columns:
        df["shared_age"] = df[smap["age_years"]]
    if "bmi" in smap and smap["bmi"] in df.columns:
        df["shared_bmi"] = df[smap["bmi"]]
    if "glucose" in smap and smap["glucose"] in df.columns:
        df["shared_glucose"] = df[smap["glucose"]]
    if "systolic_bp" in smap and smap["systolic_bp"] in df.columns:
        df["shared_systolic_bp"] = df[smap["systolic_bp"]]
    if "diastolic_bp" in smap and smap["diastolic_bp"] in df.columns:
        df["shared_diastolic_bp"] = df[smap["diastolic_bp"]]

    scol = cfg.get("smoking_col")
    if scol and scol in df.columns:
        df["shared_smoker"] = df[scol].isin(cfg["smoker_positive_values"]).astype(int)

    df["shared_disease"] = disease
    df["shared_label"] = df["_label"]

    return df.reset_index(drop=True)


def get_screening_features(disease: str):
    """Trả về (numeric, categorical) đã loại bỏ lab_features — dùng cho Track A
    (Sàng lọc, không cần xét nghiệm máu). Bệnh không khai báo lab_features
    (vd. hypertension Kaggle) trả về None (không có biến thể sàng lọc)."""
    cfg = DISEASE_CONFIGS[disease]
    if "screening_numeric_features" in cfg:
        return list(cfg["screening_numeric_features"]), list(cfg.get("screening_categorical_features", []))
    lab = set(cfg.get("lab_features", []))
    if not lab:
        return None
    numeric = [c for c in cfg["numeric_features"] if c not in lab]
    categorical = [c for c in cfg["categorical_features"] if c not in lab]
    return numeric, categorical


def build_preprocessor(disease: str, numeric_override=None, categorical_override=None) -> ColumnTransformer:
    cfg = DISEASE_CONFIGS[disease]
    numeric = numeric_override if numeric_override is not None else cfg["numeric_features"]
    categorical = categorical_override if categorical_override is not None else cfg["categorical_features"]

    # Imputer nằm BÊN TRONG pipeline (không impute trước ở clean()) để mỗi
    # lần build_preprocessor() được gọi lại (mỗi fold CV, xem cv_utils.py)
    # sẽ tạo ra một SimpleImputer MỚI, và statistics_ (median/most_frequent)
    # của nó chỉ được fit trên phần train của đúng fold đó.
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def get_feature_frame(disease: str, df: pd.DataFrame, numeric_override=None, categorical_override=None) -> pd.DataFrame:
    cfg = DISEASE_CONFIGS[disease]
    numeric = numeric_override if numeric_override is not None else cfg["numeric_features"]
    categorical = categorical_override if categorical_override is not None else cfg["categorical_features"]
    return df[numeric + categorical]


def get_label(disease: str, df: pd.DataFrame) -> pd.Series:
    return df["_label"]


def get_feature_names(preprocessor: ColumnTransformer):
    """Lấy tên đặc trưng sau khi transform (bao gồm các cột one-hot đã mở rộng),
    dùng để hiển thị nhãn trục trong SHAP summary/waterfall plot."""
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            onehot = trans.named_steps["onehot"]
            names.extend(onehot.get_feature_names_out(cols).tolist())
    return names


def _to_dense_df(Xt, names, index):
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    return pd.DataFrame(Xt, columns=names, index=index)


def fit_transform_to_df(preprocessor: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    """fit_transform() nhưng trả về DataFrame có tên cột đầy đủ, thay vì mảng
    numpy trần. Tránh cảnh báo 'X does not have valid feature names' của
    sklearn/XGBoost/LightGBM/CatBoost khi huấn luyện rồi dự đoán, đồng thời
    giữ được tên đặc trưng cho SHAP/Feature Importance ở các bước sau."""
    Xt = preprocessor.fit_transform(X)
    return _to_dense_df(Xt, get_feature_names(preprocessor), X.index)


def transform_to_df(preprocessor: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    """transform() (dùng preprocessor ĐÃ fit sẵn) nhưng trả về DataFrame có
    tên cột đầy đủ — dùng ở mọi nơi suy luận/dự đoán (Dashboard, đánh giá
    chuyên sâu...) để nhất quán với dữ liệu đã dùng khi huấn luyện."""
    Xt = preprocessor.transform(X)
    return _to_dense_df(Xt, get_feature_names(preprocessor), X.index)


if __name__ == "__main__":
    for d in DISEASE_CONFIGS:
        raw = load_raw(d)
        cleaned = clean(d, raw)
        out_path = os.path.join(PROCESSED_DIR, f"{d}_cleaned_v2.csv")
        cleaned.to_csv(out_path, index=False)
        print(d, cleaned.shape, "positive rate:", cleaned["_label"].mean().round(4))
