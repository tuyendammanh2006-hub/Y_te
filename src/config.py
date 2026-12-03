"""
config.py
=========
Cấu hình dùng chung (schema-driven) cho toàn bộ hệ thống, đúng theo tinh thần
"Adaptive Data Pipeline" của đề cương NCKH: thêm bệnh mới / đặc trưng mới chỉ
cần khai báo thêm ở đây, KHÔNG cần sửa code xử lý hay huấn luyện.

Mỗi bệnh có một entry trong DISEASE_CONFIGS mô tả:
- raw_file: tên file dữ liệu gốc (đặt trong data/raw/)
- target: tên cột nhãn
- positive_label: giá trị được coi là "mắc bệnh / nguy cơ cao" sau khi mã hoá về 0/1
- endpoint_type: bản chất của nhãn (chẩn đoán/proxy hay nguy cơ), dùng để tránh
    diễn giải AUC như bằng chứng dự đoán nguy cơ nếu đầu vào gần định nghĩa nhãn
- screening_status: trạng thái được phép dùng cho Track A và diễn giải ứng dụng
- numeric_features / categorical_features: đặc trưng đầu vào cho mô hình
- shared_map: ánh xạ đặc trưng của bệnh này sang các đặc trưng "dùng chung"
  (age_years, bmi, glucose, systolic_bp, diastolic_bp, smoker) để phục vụ
  module Phân tích đồng mắc liên bệnh (comorbidity) ở Chương 2 của đề cương.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_DIR = os.path.join(MODELS_DIR, "embeddings")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
IMAGES_DIR = os.path.join(BASE_DIR, "images")

for d in [PROCESSED_DIR, MODELS_DIR, EMBEDDINGS_DIR, REPORTS_DIR, IMAGES_DIR]:
    os.makedirs(d, exist_ok=True)

RANDOM_STATE = 42

DISEASE_CONFIGS = {
    "hypertension": {
        "label_vi": "Tăng huyết áp",
        "endpoint_type": "unverified_source_label",
        "screening_status": "not_recommended",
        "raw_file": "hypertension_dataset.csv",
        "target": "Hypertension",
        "positive_label": "High",
        "id_like": [],
        "defining_features": ["Systolic_BP", "Diastolic_BP"],
        "numeric_features": [
            "Age", "BMI", "Cholesterol", "Systolic_BP", "Diastolic_BP",
            "Alcohol_Intake", "Stress_Level", "Salt_Intake", "Sleep_Duration",
            "Heart_Rate", "LDL", "HDL", "Triglycerides", "Glucose",
        ],
        "categorical_features": [
            "Country", "Smoking_Status", "Physical_Activity_Level",
            "Family_History", "Diabetes", "Gender", "Education_Level",
            "Employment_Status",
        ],
        "shared_map": {
            "age_years": "Age",
            "bmi": "BMI",
            "glucose": "Glucose",
            "systolic_bp": "Systolic_BP",
            "diastolic_bp": "Diastolic_BP",
        },
        "smoker_positive_values": ["Current", "Former"],
        "smoking_col": "Smoking_Status",
        "gender_col": "Gender",
        "gender_map": {"Male": "Nam", "Female": "Nữ"},
    },
    "cardio": {
        "label_vi": "Bệnh tim mạch",
        "endpoint_type": "unverified_source_label",
        "screening_status": "screening_candidate",
        "raw_file": "cardio_train_cleaned.csv",
        "target": "cardio",
        "positive_label": 1,
        "id_like": ["id"],
        "defining_features": ["ap_hi", "ap_lo", "cholesterol"],
        "numeric_features": ["age_years", "height", "weight", "ap_hi", "ap_lo", "bmi"],
        "categorical_features": ["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        # Đặc trưng CẦN xét nghiệm máu (không thể tự đo/khai báo tại nhà hoặc trạm y tế xã)
        "lab_features": ["cholesterol", "gluc"],
        "shared_map": {
            "age_years": "age_years",
            "bmi": "bmi",
            "glucose": "gluc",
            "systolic_bp": "ap_hi",
            "diastolic_bp": "ap_lo",
        },
        "smoker_positive_values": [1],
        "smoking_col": "smoke",
        "gender_col": "gender",
        "gender_map": {1: "Nữ", 2: "Nam"},
    },
    "diabetes": {
        "label_vi": "Đái tháo đường",
        "endpoint_type": "diagnostic_proxy",
        "screening_status": "screening_candidate_only_without_defining_labs",
        "raw_file": "diabetes_prediction_dataset.csv",
        "target": "diabetes",
        "positive_label": 1,
        "id_like": [],
        "defining_features": ["HbA1c_level", "blood_glucose_level"],
        "numeric_features": ["age", "bmi", "HbA1c_level", "blood_glucose_level"],
        "categorical_features": ["gender", "smoking_history", "hypertension", "heart_disease"],
        "lab_features": ["HbA1c_level", "blood_glucose_level"],
        "shared_map": {
            "age_years": "age",
            "bmi": "bmi",
            "glucose": "blood_glucose_level",
        },
        "smoker_positive_values": ["current", "former", "ever", "not current"],
        "smoking_col": "smoking_history",
        "gender_col": "gender",
        "gender_map": {"Male": "Nam", "Female": "Nữ", "Other": "Khác"},
    },
    "hypertension_nhanes": {
        "label_vi": "NHANES package resample (legacy; không dùng làm nguồn chính)",
        "endpoint_type": "education_resample_not_valid_for_population_inference",
        "screening_status": "deprecated_source_not_for_primary_inference",
        "raw_file": "archive/nhanes_r_package_resample_legacy.csv",
        "target": "Hypertension",
        "positive_label": 1,
        "id_like": [],
        # QUAN TRỌNG: BPSysAve/BPDiaAve KHÔNG nằm trong numeric_features (không dùng làm
        # đầu vào mô hình) để tránh bài toán dự đoán vòng tròn (nhãn được suy trực tiếp
        # từ chính 2 biến này theo tiêu chuẩn ACC/AHA 2017). Chúng chỉ được dùng làm
        # defining_features cho Label Validity Check - đúng vai trò "biến định nghĩa lâm
        # sàng" mà KHÔNG phải đầu vào dự đoán. Mô hình dự đoán nguy cơ THẬT từ các yếu tố
        # khác (tuổi, BMI, cholesterol, hút thuốc, vận động, giấc ngủ...), mô phỏng đúng
        # bài toán "dự đoán nguy cơ tăng huyết áp từ yếu tố lối sống" trong y văn.
        "numeric_features": ["Age", "BMI", "TotChol", "DirectChol", "Pulse", "SleepHrsNight"],
        "categorical_features": ["Gender", "Diabetes", "Smoke100n", "PhysActive", "SleepTrouble", "Race1"],
        "lab_features": ["TotChol", "DirectChol"],
        "defining_features": ["BPSysAve", "BPDiaAve"],
        "shared_map": {
            "age_years": "Age",
            "bmi": "BMI",
            "systolic_bp": "BPSysAve",
            "diastolic_bp": "BPDiaAve",
        },
        "smoker_positive_values": ["Smoker"],
        "smoking_col": "Smoke100n",
        "gender_col": "Gender",
        "gender_map": {"male": "Nam", "female": "Nữ"},
    },
    "hypertension_nhanes_cdc": {
        "label_vi": "Huyết áp tăng đo tại khảo sát NHANES CDC 2009-2012",
        "endpoint_type": "single_visit_survey_measured_elevated_bp_not_confirmed_diagnosis",
        "screening_status": "research_dataset_not_clinical_external_validation",
        "raw_file": "nhanes_cdc_2009_2012.csv",
        "target": "elevated_bp_exam",
        "positive_label": 1,
        "id_like": [],
        "participant_id_col": "SEQN",
        "survey_weight_col": "WTMEC4YR",
        "survey_strata_col": "SDMVSTRA",
        "survey_psu_col": "SDMVPSU",
        "survey_cycle_col": "Cycle",
        "defining_features": ["BPXSY_mean", "BPXDI_mean"],
        "numeric_features": ["RIDAGEYR", "BMXBMI", "BMXWAIST", "BPXPLS", "INDFMPIR"],
        "categorical_features": ["RIAGENDR", "RIDRETH1"],
        "screening_numeric_features": ["RIDAGEYR", "BMXBMI", "INDFMPIR"],
        "screening_categorical_features": ["RIAGENDR", "RIDRETH1"],
        "screening_excluded_features": ["BMXWAIST", "BPXPLS"],
        "minimum_valid_bp_readings": 2,
        "label_rule": "mean(valid paired BPXSY1-4) >= 130 OR mean(valid paired BPXDI1-4) >= 80",
        "label_name": "survey_measured_elevated_bp",
        "shared_map": {
            "age_years": "RIDAGEYR",
            "bmi": "BMXBMI",
            "systolic_bp": "BPXSY_mean",
            "diastolic_bp": "BPXDI_mean",
        },
        "gender_col": "RIAGENDR",
        "gender_map": {1: "Nam", 2: "Nữ"},
    },
}

# Các mô hình ML lõi được so sánh cho MỌI bệnh (Module Risk Prediction - Mục 6.2 đề cương)
MODEL_ZOO = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]

# Kiến trúc AutoEncoder dùng chung cho Patient Embedding (Hybrid ML + DL - theo tài liệu bổ sung)
AUTOENCODER_HIDDEN_LAYERS = (32, 8, 32)  # bottleneck 8 chiều = embedding không gian ẩn
EMBEDDING_DIM = 8
TOP_K_SIMILAR = 10

# ---------------------------------------------------------------------------
# Ý TƯỞNG MỚI — ACTIONABLE RECOURSE (Counterfactual Explanation, Wachter et
# al. 2017): thay Recommendation Engine rule-based bằng đề xuất DỰA TRÊN
# CHÍNH MÔ HÌNH — "cần thay đổi CHÍNH XÁC bao nhiêu ở chỉ số nào để giảm
# mức nguy cơ?". Chỉ khai báo các đặc trưng THẬT SỰ có thể thay đổi được qua
# hành vi/lối sống (numeric: có khoảng giá trị hợp lý để dò; categorical:
# (giá trị hiện tại có hại, giá trị mục tiêu có lợi) cho lựa chọn nhị phân
# đơn giản) — KHÔNG bao gồm tuổi/giới tính (không đổi được) hay chỉ số xét
# nghiệm/sinh hiệu là chính KẾT QUẢ của bệnh (vd. HbA1c, glucose máu, huyết
# áp đo được, cholesterol — khuyến nghị "hãy giảm glucose máu" là vô nghĩa/
# lặp vòng vì đó chính là tiêu chuẩn chẩn đoán, không phải đòn bẩy hành vi).
#
# hypertension (Kaggle) KHÔNG có trong danh sách này — mô hình không có tín
# hiệu thật (xem Chương 3.5), nên đề xuất recourse từ mô hình này không có ý
# nghĩa lâm sàng, dù về mặt kỹ thuật vẫn tính được.
ACTIONABLE_FEATURES = {
    "cardio": {
        # BMI là biến dẫn xuất từ height/weight; chỉ thay đổi weight trong recourse
        # và để recourse.py tự tính lại BMI nhằm giữ counterfactual nhất quán.
        "numeric": {"weight": (30.0, 200.0)},  # (min, max) khoảng dò hợp lý về sinh lý
        "categorical_binary": {"smoke": (1, 0), "alco": (1, 0), "active": (0, 1)},  # (giá trị hại, giá trị lợi)
    },
    "diabetes": {
        "numeric": {"bmi": (15.0, 45.0)},
        "categorical_binary": {},  # smoking_history đa hạng mục, xử lý riêng trong recourse.py
    },
    "hypertension_nhanes": {
        "numeric": {"BMI": (15.0, 45.0), "SleepHrsNight": (4.0, 10.0)},
        "categorical_binary": {"Smoke100n": ("Smoker", "Non-Smoker"), "PhysActive": ("No", "Yes")},
    },
}
