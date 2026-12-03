import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "src")
sys.path.insert(0, SRC_DIR)

from config import DISEASE_CONFIGS, MODELS_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, REPORTS_DIR  # noqa: E402
from data_pipeline import get_feature_names, transform_to_df, get_screening_features  # noqa: E402
from explain import get_shap_explainer  # noqa: E402
from recommend import get_recommendations, risk_level  # noqa: E402
from embedding import find_similar_patients, load_embedding_assets  # noqa: E402
from patient_report import generate_patient_report_pdf  # noqa: E402
from composite_risk import compute_composite_risk, COMPOSITE_LABELS_VI  # noqa: E402
from recourse import compute_recourse, EVIDENCE_LIMITS as RECOURSE_LIMITS  # noqa: E402
from composite_risk import EVIDENCE_LIMITS as COMPOSITE_LIMITS  # noqa: E402
from embedding import EVIDENCE_LIMITS as EMBEDDING_LIMITS  # noqa: E402
from explain import EVIDENCE_LIMITS as SHAP_LIMITS  # noqa: E402
from advanced_evaluation import conformal_predict_single  # noqa: E402
from cv_utils import official_nested_metrics, NestedCVArtifactError  # noqa: E402

st.set_page_config(
    page_title="Hệ Thống Hỗ Trợ Quyết Định Y Tế Cá Nhân Hóa",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Newsreader', serif !important; letter-spacing: -0.01em; }
    .stApp {
        background: linear-gradient(180deg, #F7FBFE 0%, #EEF6FB 52%, #F8FBFD 100%);
        color: #142A3D;
    }
    [data-testid="stHeader"] { background: rgba(255,255,255,0.78); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F5FAFD 100%) !important;
        border-right: 1px solid #DCE7F0;
        box-shadow: 8px 0 28px rgba(20,42,61,0.04);
    }
    [data-testid="stSidebar"] * { color: #142A3D; }

    h1 { color: #0F2E44 !important; font-weight: 600 !important; }
    h2, h3 { color: #14344A !important; font-weight: 600 !important; }
    p, li, span, label { color: #3C5068; }

    /* Thẻ nội dung kiểu "báo cáo phòng khám": viền mảnh + vạch nhấn bên trái, không dùng shadow nặng */
    .glass-card {
        background: rgba(255,255,255,0.92); border: 1px solid rgba(220,231,240,0.95);
        border-left: 4px solid #1D6FA5; border-radius: 16px; padding: 22px 24px;
        margin-bottom: 18px; box-shadow: 0 12px 32px rgba(20,42,61,0.06);
        backdrop-filter: blur(8px);
    }
    .hero-card {
        background: linear-gradient(135deg, #0F4C75 0%, #1D6FA5 58%, #3C91BC 100%);
        color: white; border-radius: 22px; padding: 30px 34px; margin: 6px 0 24px;
        box-shadow: 0 18px 44px rgba(15,76,117,0.20);
    }
    .hero-card h1, .hero-card p { color: white !important; }
    .hero-eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: 12px;
        font-weight: 700; opacity: .82; margin-bottom: 8px; }
    .status-strip { display:flex; gap:10px; flex-wrap:wrap; margin: 10px 0 24px; }
    .status-pill { padding:7px 12px; border-radius:999px; background:#EAF3FA;
        border:1px solid #CFE3F0; color:#0F4C75; font-size:12px; font-weight:700; }
    .glass-card h3 { margin-top: 0; }

    /* Thẻ mức độ rủi ro - phong cách "vital sign" trong hồ sơ bệnh án */
    .risk-low, .risk-medium, .risk-high {
        border-radius: 10px; padding: 16px 18px; border: 1px solid; border-left-width: 5px;
    }
    .risk-low { background: #EDFAF2; border-color: #BFE8CE; border-left-color: #2F9E5B; color: #1D6B3D; }
    .risk-medium { background: #FEF6E7; border-color: #F3DDAA; border-left-color: #C98A1E; color: #8A5F0E; }
    .risk-high { background: #FCECEA; border-color: #F0C4BE; border-left-color: #D1483D; color: #9A2E24; }
    .risk-low h3, .risk-medium h3, .risk-high h3 { color: inherit !important; margin: 0; }

    .gradient-text { color: #1D6FA5; font-weight: 700; }

    .stButton>button {
        background: #1D6FA5 !important; color: #FFFFFF !important; border: none !important;
        font-weight: 600 !important; border-radius: 8px !important; padding: 10px 24px !important;
        transition: background 0.15s ease;
    }
    .stButton>button:hover { background: #0F4C75 !important; }

    .caveat-box {
        background: #EAF3FA; border-left: 4px solid #1D6FA5; padding: 14px 18px;
        border-radius: 8px; font-size: 14px; color: #234A63;
    }

    /* Số liệu/metric dùng font mono - cảm giác "chỉ số xét nghiệm" chính xác */
    [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: #0F2E44; }
    [data-testid="stMetricLabel"] { color: #5B7590; }

    hr { border-color: #DCE7F0 !important; }
    [data-testid="stDataFrame"] { border: 1px solid #DCE7F0; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# Bảng màu dùng chung cho Plotly & các đoạn HTML động trong file này
PAGE_BG = "#F3F8FC"
CARD_BG = "#FFFFFF"
INK = "#142A3D"
INK_MUTED = "#5B7590"
BORDER = "#DCE7F0"
PRIMARY = "#1D6FA5"
PRIMARY_DARK = "#0F4C75"
PRIMARY_TINT = "#EAF3FA"
SUCCESS = "#2F9E5B"
WARNING = "#C98A1E"
DANGER = "#D1483D"

PLOTLY_TEMPLATE = "plotly_white"
PLOTLY_LAYOUT_DEFAULTS = dict(
    font=dict(family="Inter, sans-serif", color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    title_font=dict(family="Newsreader, serif", size=18, color=INK),
)


# ---------------------------------------------------------------------------
# LOADERS (cached)
# ---------------------------------------------------------------------------
def official_perf_caption(meta):
    """Chuỗi hiển thị hiệu năng CHÍNH THỨC (Nested Outer OOF). FAIL LOUDLY
    (banner cảnh báo) thay vì âm thầm hiển thị số liệu legacy (Pooled OOF,
    full-data CV, thiên lệch chọn best-of-5 hậu nghiệm) nếu artifact
    Nested CV chưa được rerun."""
    try:
        official = official_nested_metrics(meta)
        return (
            f"Mô hình đang sử dụng: **{meta['best_model_name']}** — "
            f"ROC-AUC (Nested {official.get('outer_splits')}-Fold CV, Outer OOF, CHÍNH THỨC) "
            f"= {official['roc_auc']:.3f}"
        ), None
    except NestedCVArtifactError as e:
        return None, str(e)


@st.cache_resource
def load_model_assets(disease):
    model = joblib.load(os.path.join(MODELS_DIR, f"{disease}_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease}_preprocessor.pkl"))
    with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return model, preprocessor, meta


@st.cache_data
def load_metrics_csv(disease):
    return pd.read_csv(os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv"))


@st.cache_data
def load_test_sample(disease, n=300):
    X = pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_demo_sample_X.csv"))
    y = pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_demo_sample_y.csv")).iloc[:, 0]
    if len(X) > n:
        idx = X.sample(n, random_state=42).index
        X, y = X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)
    return X, y


def load_test_sample_screening(disease, n=100):
    X = pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_screening_demo_sample_X.csv"))
    y = pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_screening_demo_sample_y.csv")).iloc[:, 0]
    if len(X) > n:
        idx = X.sample(n, random_state=42).index
        X, y = X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)
    return X, y


@st.cache_data
def load_embedding_meta(disease):
    with open(os.path.join(EMBEDDINGS_DIR, f"{disease}_embedding_metadata.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_embeddings_2d(disease, n=2000, method="PCA"):
    _, _, _, embeddings, source_df, meta = load_embedding_assets(disease)
    if len(embeddings) > n:
        idx = np.random.RandomState(42).choice(len(embeddings), n, replace=False)
        embeddings, source_df = embeddings[idx], source_df.iloc[idx].reset_index(drop=True)

    if method == "t-SNE":
        from sklearn.manifold import TSNE
        perplexity = min(30, max(5, len(embeddings) // 100))
        coords = TSNE(n_components=2, random_state=42, perplexity=perplexity, init="pca").fit_transform(embeddings)
    elif method == "UMAP":
        import umap
        coords = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1).fit_transform(embeddings)
    else:
        coords = PCA(n_components=2, random_state=42).fit_transform(embeddings)

    out = pd.DataFrame(coords, columns=["dim1", "dim2"])
    out["label"] = source_df["_label"].map({0: "Không mắc / nguy cơ thấp", 1: "Mắc / nguy cơ cao"})
    return out


EXPERIMENT_DIR = os.path.join(REPORTS_DIR, "experiments")


@st.cache_data
def load_split_conformal_results(tag):
    """Kết quả Split Conformal (train/calibration/test tách biệt) — revision V2. None nếu chưa chạy."""
    path = os.path.join(EXPERIMENT_DIR, "split_conformal", f"{tag}_split_conformal.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_frozen_conformal(tag):
    """Mô hình ĐÓNG BĂNG + q_hat (không refit). None nếu thiếu artifact."""
    try:
        from split_conformal import FrozenConformalPredictor
        return FrozenConformalPredictor(tag)
    except Exception:
        return None


@st.cache_data
def load_experiment_json(*parts):
    path = os.path.join(EXPERIMENT_DIR, *parts)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_repeated_cv_summary(tag, mode="research"):
    path = os.path.join(EXPERIMENT_DIR, "repeated_nested_cv", mode, tag, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_central_results():
    """Single source of truth (reports/results/). None nếu chưa sinh."""
    path = os.path.join(REPORTS_DIR, "results", "results_summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data_quality():
    with open(os.path.join(REPORTS_DIR, "data_quality_report.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_advanced_eval():
    with open(os.path.join(REPORTS_DIR, "advanced_evaluation.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_model_diagnostics():
    with open(os.path.join(REPORTS_DIR, "model_diagnostics.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_comorbidity():
    with open(os.path.join(REPORTS_DIR, "comorbidity_within_dataset.json"), encoding="utf-8") as f:
        within = json.load(f)
    cross = pd.read_csv(os.path.join(REPORTS_DIR, "comorbidity_cross_dataset.csv"))
    unified = pd.read_csv(os.path.join(PROCESSED_DIR, "unified_population_shared_features.csv"))
    return within, cross, unified


def validate_patient_input(disease, data):
    """Kiểm tra tính hợp lý sinh lý của dữ liệu nhập — không thay thế giới hạn
    min/max đã đặt sẵn ở từng widget, mà bắt các tổ hợp VÔ LÝ dù từng giá trị
    riêng lẻ đều hợp lệ (vd. huyết áp tâm thu < tâm trương)."""
    errors = []
    sys_key, dia_key = None, None
    if "Systolic_BP" in data and "Diastolic_BP" in data:
        sys_key, dia_key = "Systolic_BP", "Diastolic_BP"
    elif "ap_hi" in data and "ap_lo" in data:
        sys_key, dia_key = "ap_hi", "ap_lo"
    elif "BPSysAve" in data and "BPDiaAve" in data:
        sys_key, dia_key = "BPSysAve", "BPDiaAve"
    if sys_key and data[sys_key] <= data[dia_key]:
        errors.append(f"Huyết áp tâm thu ({data[sys_key]}) phải LỚN HƠN huyết áp tâm trương ({data[dia_key]}) — vui lòng kiểm tra lại.")

    if "HDL" in data and "LDL" in data and "Cholesterol" in data:
        if data["HDL"] + data["LDL"] > data["Cholesterol"] + 50:
            errors.append("Tổng HDL + LDL cao bất thường so với Cholesterol toàn phần đã nhập — vui lòng kiểm tra lại.")

    if "height" in data and "weight" in data:
        bmi_check = data["weight"] / ((data["height"] / 100) ** 2)
        if bmi_check < 10 or bmi_check > 80:
            errors.append(f"Tổ hợp chiều cao/cân nặng cho BMI={bmi_check:.1f} — nằm ngoài khoảng sinh lý hợp lý (10-80).")

    return errors


def risk_card(prob):
    level, color = risk_level(prob)
    css = {"Thấp": "risk-low", "Trung bình": "risk-medium", "Cao": "risk-high"}[level]
    icon = {"Thấp": "💚", "Trung bình": "💛", "Cao": "❤️"}[level]

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": "#1D6FA5", "thickness": 0.3},
            "steps": [
                {"range": [0, 35], "color": "#DCFCE7"},
                {"range": [35, 70], "color": "#FEF3C7"},
                {"range": [70, 100], "color": "#FEE2E2"},
            ],
            "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.85, "value": prob * 100},
        },
    ))
    fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=20, b=10), template=PLOTLY_TEMPLATE)
    st.plotly_chart(fig_gauge, width='stretch')

    st.markdown(f"<div class='{css}'><h3>{icon} NGUY CƠ {level.upper()}</h3></div>", unsafe_allow_html=True)


def shap_contributions_for_row(disease, model, preprocessor, row_df, top_n=10):
    """Trả về DataFrame [feature, shap_value] top_n đặc trưng ảnh hưởng nhiều
    nhất (theo |shap_value|), sort tăng dần theo shap_value (để vẽ waterfall
    từ dưới lên) — dùng chung cho cả biểu đồ SHAP và Patient PDF Report."""
    X_bg, _ = load_test_sample(disease, n=100)
    Xt_bg = transform_to_df(preprocessor, X_bg)
    Xt_row = transform_to_df(preprocessor, row_df)
    names = get_feature_names(preprocessor)
    explainer = get_shap_explainer(model, Xt_bg)
    sv = explainer(Xt_row)
    vals = np.array(sv.values)
    if vals.ndim == 3:  # (n, features, classes) -> lấy lớp dương tính
        vals = vals[:, :, 1]
    contrib = pd.DataFrame({"feature": names, "shap_value": vals[0]})
    contrib["abs"] = contrib["shap_value"].abs()
    return contrib.sort_values("abs", ascending=False).head(top_n).sort_values("shap_value")


def shap_waterfall_for_row(disease, model, preprocessor, row_df):
    contrib = shap_contributions_for_row(disease, model, preprocessor, row_df)
    fig = go.Figure(go.Bar(
        x=contrib["shap_value"], y=contrib["feature"], orientation="h",
        marker_color=np.where(contrib["shap_value"] > 0, "#D1483D", "#2F9E5B"),
    ))
    fig.update_layout(
        title="Top 10 yếu tố ảnh hưởng đến dự đoán của bệnh nhân này (SHAP)",
        template=PLOTLY_TEMPLATE, height=420,
        xaxis_title="Mức đóng góp vào xác suất rủi ro (SHAP value)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# SIDEBAR NAV
# ---------------------------------------------------------------------------
st.sidebar.markdown("<h2 style='text-align:center; color:#1D6FA5;'>🩺 AI Health Care</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align:center; color:#5B7590; font-size:13px;'>Adaptive Explainable Personalized<br>Healthcare Decision Support System</p>", unsafe_allow_html=True)
st.sidebar.markdown("<div style='height:1px;background:#DCE7F0;margin:18px 0 12px;'></div>", unsafe_allow_html=True)
st.sidebar.warning("This is a research prototype, not a medical diagnosis system.")
menu = st.sidebar.radio(
    "CHỌN TRANG CHỨC NĂNG:",
    [
        "🏠 Trang Chủ",
        "🩺 Đánh Giá Chất Lượng Dữ Liệu",
        "🩺 Dự Đoán & Giải Thích",
        "🩸 Sàng Lọc Không Xét Nghiệm",
        "🫀 Bảng Nguy Cơ Chuyển Hóa Tổng Hợp",
        "🧬 Bệnh Nhân Tương Tự",
        "🔗 Phân Tích Đồng Mắc",
        "📊 So Sánh Mô Hình",
        "🔬 Đánh Giá Chuyên Sâu",
        "🧠 Deep Learning & Embedding",
        "🎓 Thông Tin Đề Tài",
    ],
)

DISEASE_LABELS = {d: cfg["label_vi"] for d, cfg in DISEASE_CONFIGS.items()}


def _available_model_diseases():
    return [d for d in DISEASE_CONFIGS if os.path.exists(os.path.join(MODELS_DIR, f"{d}_best_model.pkl"))]


def _available_screening_diseases():
    return [
        d for d in DISEASE_CONFIGS
        if DISEASE_CONFIGS[d].get("lab_features")
        and os.path.exists(os.path.join(MODELS_DIR, f"{d}_screening_best_model.pkl"))
    ]


def _available_embedding_diseases():
    return [d for d in DISEASE_CONFIGS if os.path.exists(os.path.join(EMBEDDINGS_DIR, f"{d}_embedding_metadata.json"))]

# ===========================================================================
# 1. HOME
# ===========================================================================
if menu == "🏠 Trang Chủ":
    st.markdown("""<div class='hero-card'>
      <div class='hero-eyebrow'>AI HEALTHCARE • RESEARCH PROTOTYPE</div>
      <h1>Hệ Thống Hỗ Trợ Quyết Định Y Tế Cá Nhân Hóa</h1>
      <p>Adaptive Machine Learning + Explainable AI + Patient Representation Learning — một dashboard nghiên cứu tập trung vào dự đoán, giải thích, độ tin cậy và kiểm tra chất lượng dữ liệu.</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("<div class='status-strip'><span class='status-pill'>✓ Nested CV methodology</span><span class='status-pill'>✓ XAI / SHAP</span><span class='status-pill'>✓ Fairness & Robustness</span><span class='status-pill'>✓ Split Conformal (held-out test)</span><span class='status-pill'>Research prototype — not a medical diagnosis system</span></div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class='glass-card'><h3 style='color:#1D6FA5;'>🫀 Tăng Huyết Áp</h3>
        <p style='color:#5B7590;'>174.982 bệnh nhân, 22 đặc trưng lâm sàng & lối sống (huyết áp, cholesterol, muối, stress...).</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class='glass-card'><h3 style='color:#1D6FA5;'>❤️ Bệnh Tim Mạch</h3>
        <p style='color:#5B7590;'>68.699 bệnh nhân sau làm sạch, đặc trưng sinh trắc học & xét nghiệm (cholesterol, glucose, huyết áp).</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class='glass-card'><h3 style='color:#1D6FA5;'>🍬 Đái Tháo Đường</h3>
        <p style='color:#5B7590;'>96.128 bệnh nhân sau làm sạch, đặc trưng HbA1c, đường huyết, BMI, tiền sử bệnh nền.</p></div>""", unsafe_allow_html=True)

    st.markdown("### 🏗️ Kiến trúc hệ thống")
    st.markdown("""
    <div class='glass-card'>
    <pre style='color:#3C5068; font-size:13px;'>
 3 Bộ dữ liệu y tế → Adaptive Data Pipeline (schema dùng chung, config-driven)
        │
        ├── Nhánh Machine Learning: LogReg / RandomForest / XGBoost / LightGBM / CatBoost
        │        → chọn mô hình tốt nhất theo ROC-AUC → SHAP Explainability
        │
        └── Nhánh Deep Learning: AutoEncoder (encoder-bottleneck-decoder)
                 → Patient Embedding 8 chiều → Similarity Search (kNN)
                 → Tìm bệnh nhân tương tự → Gợi ý hành động cá nhân hóa

        + Phân tích đồng mắc liên bệnh (đặc trưng dùng chung: tuổi, BMI, glucose, huyết áp)
        + Dashboard Streamlit tổng hợp toàn bộ pipeline ở trên
    </pre>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='caveat-box'>
    ⚠️ <b>Phát hiện quan trọng cần nêu khi bảo vệ:</b> qua thực nghiệm (mục "So Sánh Mô Hình"),
    bộ dữ liệu <b>Tăng huyết áp (Kaggle)</b> cho AUC ~0.50 ở toàn bộ 5 mô hình và nhãn không nhất quán
    với huyết áp đo hay các đặc trưng trong cùng tập dữ liệu (chưa đủ cơ sở kết luận nguồn gốc tạo
    nhãn). Đây là một phát hiện thực nghiệm trung thực nên trình bày rõ trong báo cáo, không nên che
    giấu hay "chọn số đẹp".
    </div>
    """, unsafe_allow_html=True)

# ===========================================================================
# 1b. DATASET QUALITY ASSESSMENT (Data Quality + Label Validity + Univariate Leakage Risk Screening)
# ===========================================================================
elif menu == "🩺 Đánh Giá Chất Lượng Dữ Liệu":
    st.markdown("<h1>🩺 Dataset <span class='gradient-text'>Quality Assessment</span></h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='caveat-box'>
    Đây là bước chạy <b>TRƯỚC khi huấn luyện mô hình</b>, đúng tinh thần pipeline chuyên nghiệp:<br>
    <code>Dataset → Data Quality Check → Label Validity Check → Univariate Leakage Risk Screening → Model Training → Evaluation</code><br>
    thay vì chỉ có <code>Dataset → Train → Accuracy</code>. Mọi kết luận Pass/Warning/Fail đều dựa trên
    <b>ngưỡng định lượng tường minh</b> (xem cột "Tiêu chí"), không phải nhận định chủ quan.
    </div>
    """, unsafe_allow_html=True)

    dq = load_data_quality()
    icon_map = {"✅ Pass": "🟢", "⚠️ Warning": "🟡", "❌ Fail": "🔴", "ℹ️ N/A": "⚪"}

    dq_diseases = [d for d in DISEASE_CONFIGS if d in dq]
    st.markdown(f"### Dataset Health Score — Tổng quan {len(dq_diseases)} bộ dữ liệu")
    st.caption("Chỉ số HEURISTIC (trọng số tự đặt theo mức độ quan trọng chủ quan của nhóm cho từng kiểm tra bên dưới, không phải một thước đo đã được chuẩn hoá/kiểm định) — dùng để so sánh nhanh, tương đối giữa các bộ dữ liệu trong cùng đề tài.")
    score_cols = st.columns(max(len(dq_diseases), 1))
    for col, disease in zip(score_cols, dq_diseases):
        report = dq[disease]
        score = report["health_score"]
        color = "#2F9E5B" if score >= 85 else ("#C98A1E" if score >= 60 else "#D1483D")
        with col:
            st.markdown(f"""
            <div class='glass-card' style='text-align:center;'>
                <p style='color:#5B7590; margin-bottom:4px;'>{DISEASE_LABELS[disease]}</p>
                <h1 style='color:{color}; margin:0;'>{score:.1f}<span style='font-size:16px; color:#5B7590;'>/100</span></h1>
                <p style='margin-top:6px;'>{icon_map[report['overall_status']]} {report['overall_status']}</p>
            </div>
            """, unsafe_allow_html=True)

    disease = st.selectbox("Xem chi tiết:", dq_diseases, format_func=lambda d: DISEASE_LABELS[d], key="dq_disease")
    report = dq[disease]

    st.markdown(f"### Dataset Health Report — {DISEASE_LABELS[disease]}")
    rows = [{"Kiểm tra": c["check"], "Kết quả": f"{icon_map[c['status']]} {c['status']}",
             "Tiêu chí (ngưỡng định lượng)": c["criterion"], "Chi tiết": c["detail"]} for c in report["checks"]]
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

    st.markdown("**Phân rã điểm Dataset Health Score:**")
    breakdown_df = pd.DataFrame(report["health_score_breakdown"])
    fig_bd = px.bar(breakdown_df, x="earned", y="check", orientation="h", template=PLOTLY_TEMPLATE,
                     title=f"Điểm đạt được / trọng số tối đa mỗi kiểm tra (tổng = {report['health_score']}/100)",
                     hover_data=["weight", "status"])
    fig_bd.update_layout(height=320, xaxis_title="Điểm đạt được", yaxis_title="")
    st.plotly_chart(fig_bd, width='stretch')

    label_check = next(c for c in report["checks"] if c["check"] == "Label Validity")
    if label_check.get("raw_results"):
        st.markdown("### Chi tiết Label Validity Check (Cohen's d + AUC đơn biến + Mann-Whitney U)")
        lv_df = pd.DataFrame(label_check["raw_results"])[
            ["feature", "cohens_d", "auc", "mannwhitney_p", "mean_positive", "mean_negative", "conclusion"]
        ]
        lv_df.columns = ["Biến định nghĩa", "Cohen's d", "AUC đơn biến", "p-value (Mann-Whitney)", "TB nhóm dương", "TB nhóm âm", "Kết luận"]
        st.dataframe(lv_df.style.format({"Cohen's d": "{:.4f}", "AUC đơn biến": "{:.4f}", "p-value (Mann-Whitney)": "{:.4g}"}),
                     width='stretch', hide_index=True)
        st.caption(label_check["criterion"])

    if label_check.get("warning_message"):
        st.error(f"⚠️ **Cảnh báo (Label Validity):** {label_check['warning_message']}")
        st.markdown("""
        <div class='caveat-box'>
        <b>Diễn giải theo hướng nghiên cứu (không phải "mô hình kém"):</b> pipeline phát hiện
        bộ dữ liệu này có dấu hiệu <b>mất tính nhất quán giữa nhãn và các biến lâm sàng cốt lõi</b>
        theo tiêu chí định lượng ở trên. Đây là hạn chế của NGUỒN DỮ LIỆU, không phải bằng chứng
        cho thấy bài toán này là không thể dự đoán được (xem đối chiếu benchmark ở trang
        "Đánh Giá Chuyên Sâu").
        </div>
        """, unsafe_allow_html=True)
    elif report["overall_status"] == "⚠️ Warning":
        st.warning("Bộ dữ liệu có một vài điểm cần lưu ý (xem chi tiết ở bảng trên) nhưng không có vấn đề nghiêm trọng về tính hợp lệ của nhãn.")
    else:
        st.success("Bộ dữ liệu vượt qua toàn bộ kiểm tra chất lượng — an toàn để huấn luyện và diễn giải kết quả.")

# ===========================================================================
# 2. PREDICTION + SHAP
# ===========================================================================
    # ------------------------------------------------------------------
    # REVISION V2: Label Validity mở rộng, Controlled Label Noise, Health Score sensitivity
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 🧪 Label Validity — so sánh giữa các dataset (revision V2)")
    st.caption("Nguồn: reports/experiments/label_validity/. Bằng chứng chỉ NHẤT QUÁN/KHÔNG NHẤT QUÁN với biến định nghĩa; không kết luận cơ chế sinh nhãn và không khẳng định nguồn gốc dữ liệu.")
    lv_rows = []
    for d_ in DISEASE_CONFIGS:
        lv_ = load_experiment_json("label_validity", f"{d_}_label_validity_extended.json")
        if not lv_:
            continue
        for fs_ in lv_["defining_feature_stats"]:
            lv_rows.append({"dataset": d_, "feature": fs_["feature"], "auc": fs_["auc_raw_direction"],
                            "lo": fs_["auc_ci95"][0], "hi": fs_["auc_ci95"][1], "d": fs_["cohens_d"],
                            "d_lo": fs_["cohens_d_ci95"][0], "d_hi": fs_["cohens_d_ci95"][1], "mw_p": fs_["mannwhitney_p"]})
    if lv_rows:
        lv_df = pd.DataFrame(lv_rows)
        lv_df["label"] = lv_df["dataset"] + " · " + lv_df["feature"]
        fig_lv = go.Figure(go.Scatter(x=lv_df["auc"], y=lv_df["label"], mode="markers",
                                      error_x=dict(type="data", symmetric=False, array=lv_df["hi"] - lv_df["auc"], arrayminus=lv_df["auc"] - lv_df["lo"]),
                                      marker=dict(size=9, color="#1D6FA5"), name="AUC đơn biến (CI 95%, DeLong)"))
        fig_lv.add_vline(x=0.5, line_dash="dash", line_color="gray", annotation_text="AUC = 0.5 (không phân biệt)")
        fig_lv.update_layout(template=PLOTLY_TEMPLATE, height=360, title="AUC đơn biến của biến định nghĩa nhãn theo dataset",
                             xaxis_title="ROC-AUC (nhãn vs biến định nghĩa)", yaxis_title="Dataset · biến", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_lv, width='stretch')
        st.caption("Chú giải: chấm = ước lượng, thanh = CI 95% (DeLong). Biến định nghĩa đo mm Hg (huyết áp), %, mg/dL. Nguồn: label_validity_extended.json.")
        st.dataframe(lv_df[["dataset", "feature", "d", "d_lo", "d_hi", "auc", "lo", "hi", "mw_p"]].round(4), hide_index=True, width='stretch')
        htn_ = load_experiment_json("label_validity", "hypertension_label_validity_extended.json")
        if htn_ and htn_.get("label_feature_consistency"):
            c0_ = htn_["label_feature_consistency"][0]
            st.info(f"Hypertension (Kaggle): nhãn vs quy tắc huyết áp chuẩn → agreement {c0_['agreement']:.3f}, Cohen κ = {c0_['cohens_kappa']:.3f} "
                    f"(κ≈0 nghĩa là không có liên hệ vượt mức ngẫu nhiên giữa nhãn và quy tắc đó). Đây là phát hiện cần tái kiểm chứng, không phải kết luận về cơ chế sinh nhãn.")
    else:
        st.info("NOT COMPLETED: chưa có kết quả label_validity (python src/label_validity_extended.py).")

    st.markdown("## 🎚️ Controlled Label Noise — detector có phát hiện nhãn bị làm nhiễu không?")
    ln_ = load_experiment_json("label_noise_experiment", "summary.json")
    if ln_:
        ds_sel = st.selectbox("Dataset:", sorted({r["dataset"] for r in ln_["dataset_level_detection"]}), key="noise_ds")
        fig_n = go.Figure()
        for t_ in sorted({r["noise_type"] for r in ln_["dataset_level_detection"]}):
            rr_ = sorted([r for r in ln_["dataset_level_detection"] if r["dataset"] == ds_sel and r["noise_type"] == t_], key=lambda r: r["noise_level"])
            fig_n.add_trace(go.Scatter(x=[r["noise_level"] * 100 for r in rr_], y=[r["ds_flag_rate"] for r in rr_], mode="lines+markers", name=t_))
        fig_n.update_layout(template=PLOTLY_TEMPLATE, height=340, title=f"{ds_sel}: tỉ lệ lần chạy bị Label Validity gắn cờ theo mức nhiễu",
                            xaxis_title="Mức nhiễu danh nghĩa ρ (%)", yaxis_title="Tỉ lệ bị gắn cờ (ρ=0: báo động giả)", yaxis_range=[-0.02, 1.02],
                            margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_n, width='stretch')
        cfg_n = ln_["configuration"]
        st.caption(f"Nguồn: reports/experiments/label_noise_experiment/ ({cfg_n['n_seeds_detector']} seeds/ô). Ngưỡng detector cố định, không tinh chỉnh. 'Sạch' = nhãn gốc của dataset (không đảm bảo hoàn toàn sạch). Kết quả báo cáo nguyên trạng, kể cả khi detector không phát hiện được một dạng/mức nhiễu.")
        inst_ = pd.DataFrame([r for r in ln_["instance_level_detection"] if r["dataset"] == ds_sel and r["noise_level"] == 0.2])
        if len(inst_):
            st.dataframe(inst_[["noise_type", "precision_mean", "recall_mean", "specificity_mean", "fpr_mean", "f1_mean", "roc_auc_mean"]].round(3), hide_index=True, width='stretch')
            st.caption("Detector mức từng mẫu (confident-learning-style) tại ρ=20%.")
        if "detector_comparison" in ln_:
            dc_ = pd.DataFrame([r for r in ln_["detector_comparison"] if r["dataset"] == ds_sel and r["noise_level"] == 0.2])
            if len(dc_):
                st.markdown("**So sánh với baseline Confident Learning (`cleanlab`) tại ρ=20% (cùng OOF probs):**")
                st.dataframe(dc_[["noise_type", "inst_precision", "cleanlab_precision", "inst_recall", "cleanlab_recall", "inst_fpr", "cleanlab_fpr", "inst_f1", "cleanlab_f1"]].round(3), hide_index=True, width='stretch')
    else:
        st.info("NOT COMPLETED: chưa có kết quả label_noise_experiment.")

    st.markdown("## ⚖️ Health Score — Sensitivity & Ablation")
    hs_ = load_experiment_json("health_score_sensitivity", "summary.json")
    if hs_:
        st.warning("Health Score là framework đề xuất (heuristic), chưa được kiểm chứng ngoài nghiên cứu này; trọng số chủ quan, KHÔNG phải chuẩn quốc tế.")
        st.write({"Discrimination AUC (nhiễu đối xứng) — Full": round(hs_["mean_discrimination_full"], 3),
                  "Traditional only (không Label Validity)": round(hs_["mean_discrimination_traditional_only"], 3),
                  "Without Label Validity": round(hs_["mean_discrimination_without_label_validity"], 3),
                  "Label Validity only": round(hs_["mean_discrimination_label_validity_only"], 3)})
        st.caption("Discrimination AUC = khả năng (100 − Health Score) tách dữ liệu nhiễu khỏi dữ liệu sạch; 0.5 = không phân biệt. Nguồn: reports/experiments/health_score_sensitivity/.")
    else:
        st.info("NOT COMPLETED: chưa có kết quả health_score_sensitivity.")

elif menu == "🩺 Dự Đoán & Giải Thích":
    st.markdown("<h1>🩺 Dự Đoán & Giải Thích <span class='gradient-text'>Theo Từng Bệnh Nhân</span></h1>", unsafe_allow_html=True)
    disease = st.selectbox("Chọn bài toán:", _available_model_diseases(), format_func=lambda d: DISEASE_LABELS[d])
    model, preprocessor, meta = load_model_assets(disease)
    _caption, _pending_msg = official_perf_caption(meta)
    if _caption:
        st.caption(_caption)
    else:
        st.warning(f"⚠️ Nested CV artifacts not found — {_pending_msg}")

    input_data = {}
    if disease == "hypertension":
        c1, c2, c3 = st.columns(3)
        with c1:
            input_data["Age"] = st.slider("Tuổi", 18, 89, 45)
            input_data["Gender"] = st.selectbox("Giới tính", ["Male", "Female"])
            input_data["Country"] = st.selectbox("Quốc gia", ['Argentina','Australia','Brazil','Canada','China','France','Germany','India','Indonesia','Italy','Japan','Mexico','Russia','Saudi Arabia','South Africa','South Korea','Spain','Turkey','UK','USA'])
            input_data["BMI"] = st.number_input("BMI", 15.0, 50.0, 24.0)
            input_data["Systolic_BP"] = st.number_input("Huyết áp tâm thu (mmHg)", 80, 220, 120)
            input_data["Diastolic_BP"] = st.number_input("Huyết áp tâm trương (mmHg)", 50, 140, 80)
            input_data["Heart_Rate"] = st.number_input("Nhịp tim (bpm)", 40, 160, 75)
        with c2:
            input_data["Cholesterol"] = st.number_input("Cholesterol toàn phần", 100, 400, 200)
            input_data["LDL"] = st.number_input("LDL", 40, 250, 120)
            input_data["HDL"] = st.number_input("HDL", 20, 100, 50)
            input_data["Triglycerides"] = st.number_input("Triglycerides", 50, 400, 150)
            input_data["Glucose"] = st.number_input("Glucose", 60, 300, 100)
            input_data["Salt_Intake"] = st.number_input("Lượng muối (g/ngày)", 1.0, 20.0, 6.0)
            input_data["Sleep_Duration"] = st.number_input("Giờ ngủ/đêm", 3.0, 12.0, 7.0)
        with c3:
            input_data["Smoking_Status"] = st.selectbox("Hút thuốc", ["Never", "Current", "Former"])
            input_data["Alcohol_Intake"] = st.number_input("Rượu bia (đơn vị/tuần)", 0.0, 30.0, 2.0)
            input_data["Physical_Activity_Level"] = st.selectbox("Mức vận động", ["Low", "Moderate", "High"])
            input_data["Family_History"] = st.selectbox("Tiền sử gia đình", ["No", "Yes"])
            input_data["Diabetes"] = st.selectbox("Đang mắc tiểu đường?", ["No", "Yes"])
            input_data["Stress_Level"] = st.slider("Mức stress (1-10)", 1, 10, 5)
            input_data["Education_Level"] = st.selectbox("Học vấn", ["Primary", "Secondary", "Tertiary"])
            input_data["Employment_Status"] = st.selectbox("Việc làm", ["Employed", "Unemployed", "Retired"])

    elif disease == "cardio":
        c1, c2, c3 = st.columns(3)
        with c1:
            age_years = st.slider("Tuổi", 20, 80, 45)
            input_data["age_years"] = age_years
            gender_label = st.selectbox("Giới tính", ["Nữ", "Nam"])
            input_data["gender"] = 1 if gender_label == "Nữ" else 2
            height = st.number_input("Chiều cao (cm)", 120, 210, 165)
            weight = st.number_input("Cân nặng (kg)", 30.0, 200.0, 65.0)
        with c2:
            input_data["ap_hi"] = st.number_input("Huyết áp tâm thu (mmHg)", 70, 240, 120)
            input_data["ap_lo"] = st.number_input("Huyết áp tâm trương (mmHg)", 40, 180, 80)
            input_data["cholesterol"] = st.selectbox("Cholesterol (1=bình thường,2=cao,3=rất cao)", [1, 2, 3])
            input_data["gluc"] = st.selectbox("Glucose (1=bình thường,2=cao,3=rất cao)", [1, 2, 3])
        with c3:
            input_data["smoke"] = 1 if st.checkbox("Hút thuốc") else 0
            input_data["alco"] = 1 if st.checkbox("Uống rượu bia") else 0
            input_data["active"] = 1 if st.checkbox("Vận động thể chất thường xuyên", value=True) else 0
        input_data["height"] = height
        input_data["weight"] = weight
        input_data["bmi"] = round(weight / ((height / 100) ** 2), 1)
        st.caption(f"BMI tính toán tự động: **{input_data['bmi']}**")

    elif disease == "diabetes":
        c1, c2 = st.columns(2)
        with c1:
            input_data["gender"] = st.selectbox("Giới tính", ["Female", "Male", "Other"])
            input_data["age"] = st.slider("Tuổi", 1, 90, 40)
            input_data["bmi"] = st.number_input("BMI", 12.0, 60.0, 24.0)
            input_data["HbA1c_level"] = st.number_input("HbA1c (%)", 3.5, 12.0, 5.5)
        with c2:
            input_data["blood_glucose_level"] = st.number_input("Đường huyết (mg/dL)", 60, 300, 110)
            input_data["hypertension"] = 1 if st.checkbox("Đang bị tăng huyết áp") else 0
            input_data["heart_disease"] = 1 if st.checkbox("Đang bị bệnh tim") else 0
            input_data["smoking_history"] = st.selectbox("Tiền sử hút thuốc", ["never", "No Info", "current", "former", "ever", "not current"])

    elif disease == "hypertension_nhanes":
        st.info("💡 Bộ dữ liệu NHANES-derived (bắt nguồn từ NHANES) — huyết áp KHÔNG được dùng làm đầu vào (tránh dự đoán vòng tròn); mô hình dự đoán nguy cơ từ yếu tố lối sống/nhân trắc.")
        c1, c2 = st.columns(2)
        with c1:
            input_data["Age"] = st.slider("Tuổi", 18, 80, 45)
            input_data["Gender"] = st.selectbox("Giới tính", ["male", "female"])
            input_data["BMI"] = st.number_input("BMI", 12.0, 80.0, 27.0)
            input_data["TotChol"] = st.number_input("Cholesterol toàn phần (mmol/L)", 1.0, 15.0, 4.8)
            input_data["DirectChol"] = st.number_input("HDL Cholesterol (mmol/L)", 0.3, 4.0, 1.3)
            input_data["Pulse"] = st.number_input("Nhịp mạch (bpm)", 40, 130, 72)
        with c2:
            input_data["Diabetes"] = st.selectbox("Đang mắc tiểu đường?", ["No", "Yes"])
            input_data["Smoke100n"] = st.selectbox("Hút thuốc (>100 điếu trong đời)?", ["Non-Smoker", "Smoker"])
            input_data["PhysActive"] = st.selectbox("Vận động thể chất thường xuyên?", ["Yes", "No"])
            input_data["SleepHrsNight"] = st.number_input("Giờ ngủ/đêm", 2.0, 12.0, 7.0)
            input_data["SleepTrouble"] = st.selectbox("Khó ngủ?", ["No", "Yes"])
            input_data["Race1"] = st.selectbox("Chủng tộc (theo phân loại NHANES)", ["White", "Black", "Hispanic", "Mexican", "Asian", "Other"])

    if st.button("🔍 Phân Tích & Dự Đoán", width='stretch'):
        validation_errors = validate_patient_input(disease, input_data)
        if validation_errors:
            for err in validation_errors:
                st.error(f"⚠️ {err}")
            st.stop()

        row_df = pd.DataFrame([input_data])
        Xt = transform_to_df(preprocessor, row_df)
        prob = model.predict_proba(Xt)[0, 1]

        st.markdown("---")
        colA, colB = st.columns([1, 1])
        with colA:
            st.markdown("## 📊 Kết quả")
            risk_card(prob)

            # --- Prediction Probability (mô hình triển khai) TÁCH BIỆT với Prediction Set (Split Conformal) ---
            st.caption("**Prediction Probability** ở trên là xác suất của mô hình triển khai (huấn luyện trên 100% dữ liệu). "
                       "**Prediction Set** dưới đây là kết quả riêng của phương pháp Split Conformal, dùng một mô hình ĐÓNG BĂNG khác (huấn luyện trên 60% dữ liệu).")
            frozen = load_frozen_conformal(disease)
            sc_res = load_split_conformal_results(disease)
            if frozen is not None and sc_res is not None:
                try:
                    cp = frozen.predict(row_df)
                    tgt = sc_res["target_coverage"] * 100
                    te_cov = sc_res["independent_test"]["coverage"] * 100
                    cal_cov = sc_res["calibration_coverage"] * 100
                    prob_txt = f"xác suất của mô hình đóng băng = {cp['frozen_model_probability']*100:.1f}%"
                    if cp["status"] == "empty":
                        st.warning(f"🎯 **Prediction Set = {{}} (RỖNG)** — {prob_txt}. Đây là loại kết quả riêng, KHÔNG phải 'âm tính' và không phải 'không chắc chắn'; "
                                   "nên coi là ca bất thường so với dữ liệu hiệu chỉnh.")
                    elif cp["status"] == "uncertain":
                        st.warning(f"🎯 **Prediction Set = {{0, 1}} (KHÔNG CHẮC CHẮN)** — {prob_txt}. Mô hình không đủ cơ sở loại trừ cả hai nhãn ở mức mục tiêu {tgt:.0f}%.")
                    else:
                        lab = "dương tính (nguy cơ)" if cp["status"] == "positive" else "âm tính (không nguy cơ)"
                        st.success(f"🎯 **Prediction Set = {{{cp['set'][0]}}}** → {lab} — {prob_txt}.")
                    st.caption(f"Coverage mục tiêu: {tgt:.0f}% | Calibration coverage: {cal_cov:.1f}% | Independent-test coverage: {te_cov:.1f}% "
                               f"(n_test={sc_res['n_test']:,}). ⚠️ Đây KHÔNG phải đảm bảo {tgt:.0f}% cho bệnh nhân mới/quần thể khác; "
                               "coverage theo từng lớp có thể khác (xem trang Đánh Giá Chuyên Sâu, mục 3.5).")
                except Exception as e:
                    st.info(f"Không tính được Prediction Set cho đầu vào này ({type(e).__name__}).")
            else:
                st.info("Chưa có artifact Split Conformal cho bài toán này. Chạy: `python src/split_conformal.py` — "
                        "không hiển thị tập dự đoán/độ phủ khi chưa có cơ sở.")

            recommendations_list = get_recommendations(disease, input_data, prob)
            with st.expander("🩺 Gợi ý hành động cá nhân hóa (rule-based)", expanded=True):
                for line in recommendations_list:
                    st.write(line)

            recourse_labels = {
                "weight": "Cân nặng (kg)", "bmi": "BMI", "BMI": "BMI", "smoke": "Hút thuốc", "Smoke100n": "Hút thuốc",
                "alco": "Rượu bia", "active": "Vận động", "PhysActive": "Vận động",
                "SleepHrsNight": "Số giờ ngủ/đêm",
            }
            recourse = compute_recourse(disease, model, preprocessor, row_df, prob, feature_labels=recourse_labels)
            if recourse is not None:
                with st.expander("🎯 Actionable Recourse — Đề xuất dựa trên chính mô hình (Ý tưởng mới)", expanded=False):
                    st.caption("Khác với gợi ý rule-based ở trên (quy tắc cố định), phần này TỰ ĐỘNG DÒ NGƯỢC ra chính xác cần thay đổi bao nhiêu ở các yếu tố lối sống để mô hình dự đoán nguy cơ giảm xuống 1 mức thấp hơn — dựa trên chính mô hình đã huấn luyện (Wachter et al., 2017), không phải quy tắc viết tay. Chỉ tính trên các yếu tố LỐI SỐNG (cân nặng/BMI dẫn xuất, hút thuốc, vận động, giấc ngủ) — không tính trên tuổi hay chỉ số xét nghiệm (vốn là KẾT QUẢ của bệnh, không phải đòn bẩy).")
                    st.warning("⚠️ " + RECOURSE_LIMITS)
                    if recourse["target_prob"] is None:
                        st.success(recourse["message"])
                    else:
                        st.info(f"Mục tiêu: giảm xuống mức **{recourse['target_level']}** (xác suất < {recourse['target_prob']*100:.0f}%)")
                        for opt in recourse["numeric_options"]:
                            if opt["reachable"]:
                                st.write(f"- Đổi **{opt['label']}** từ {opt['current']:.1f} → {opt['target']:.1f} (thay đổi {opt['delta']:+.1f}) → có thể đạt mục tiêu nếu thay đổi MỘT MÌNH yếu tố này.")
                            else:
                                st.write(f"- Thay đổi **{opt['label']}** một mình (trong khoảng hợp lý) KHÔNG đủ để đạt mục tiêu — cần kết hợp thêm yếu tố khác.")
                        for opt in recourse["categorical_options"]:
                            st.write(f"- Đổi **{opt['label']}**: {opt['current']} → {opt['suggested']} → xác suất giảm còn {opt['resulting_prob']*100:.1f}% (nếu chỉ đổi riêng yếu tố này).")
                        if recourse["combined"]:
                            c = recourse["combined"]
                            changes_str = ", ".join(f"{recourse_labels.get(k,k)}={v}" for k, v in c["changes"].items())
                            if c["reaches_target"]:
                                st.success(f"✅ Kết hợp TẤT CẢ thay đổi trên ({changes_str}) → xác suất giảm còn {c['resulting_prob']*100:.1f}%, đạt mục tiêu.")
                            else:
                                st.warning(f"⚠️ Kết hợp TẤT CẢ thay đổi lối sống khả thi ({changes_str}) → xác suất chỉ giảm còn {c['resulting_prob']*100:.1f}%, CHƯA đủ để đạt mục tiêu — các yếu tố không thay đổi được (tuổi, chỉ số xét nghiệm hiện tại...) vẫn đóng góp nhiều vào nguy cơ. Đây là lúc cần bác sĩ tư vấn thêm, không chỉ dựa vào thay đổi lối sống.")
                    st.caption("⚠️ Đây là ước tính dựa trên mô hình thống kê, KHÔNG phải chỉ định y khoa. Một số thay đổi đề xuất có thể lớn hơn mức khả thi/an toàn trong thực tế — luôn tham khảo bác sĩ trước khi thay đổi lớn về lối sống.")

            # Fairness Mitigation: hiển thị song song kết quả theo ngưỡng đã hiệu chỉnh
            # theo giới tính (đọc trực tiếp từ advanced_evaluation.json — cùng nguồn dữ
            # liệu với trang "Đánh Giá Chuyên Sâu" mục 5️⃣.1, tránh 2 nguồn có thể lệch nhau).
            gender_col = DISEASE_CONFIGS[disease].get("gender_col")
            if gender_col and gender_col in input_data:
                fm_all = load_advanced_eval()
                fm = fm_all.get(disease, {}).get("fairness_mitigation")
                if fm:
                    gender_map = DISEASE_CONFIGS[disease].get("gender_map", {})
                    patient_group = gender_map.get(input_data[gender_col], str(input_data[gender_col]))
                    group_thresh = fm["per_group_thresholds"].get(patient_group)
                    if group_thresh is not None:
                        with st.expander("⚖️ Kết quả theo ngưỡng đã hiệu chỉnh công bằng (Fairness Mitigation)", expanded=False):
                            st.caption(f"Nhóm giới tính: **{patient_group}** | Ngưỡng mặc định: 0,500 | Ngưỡng đã hiệu chỉnh: **{group_thresh:.3f}**")
                            adjusted_label = "Dương tính (nguy cơ cao)" if prob >= group_thresh else "Âm tính (nguy cơ thấp/trung bình)"
                            default_label = "Dương tính (nguy cơ cao)" if prob >= 0.5 else "Âm tính (nguy cơ thấp/trung bình)"
                            st.write(f"- Theo ngưỡng mặc định (0,5): **{default_label}**")
                            st.write(f"- Theo ngưỡng đã hiệu chỉnh theo nhóm ({patient_group}): **{adjusted_label}**")
                            if adjusted_label != default_label:
                                st.warning("⚠️ Hai ngưỡng cho kết quả KHÁC NHAU đối với ca này — minh hoạ trực tiếp tác động của Fairness Mitigation (xem Chương 4.7 báo cáo và mục 5️⃣.1 ở trang Đánh Giá Chuyên Sâu). Ngưỡng được xác định và đánh giá bằng Nested 5-Fold CV (không dùng chung dữ liệu cho cả 2 việc) — không dùng thay thế đánh giá lâm sàng.")
                            else:
                                st.caption("Cả 2 ngưỡng cho cùng kết luận ở ca này.")
        with colB:
            st.markdown("## 🔬 Giải thích dự đoán (SHAP)")
            st.caption("⚠️ " + SHAP_LIMITS)
            with st.spinner("Đang tính SHAP values..."):
                shap_contrib = shap_contributions_for_row(disease, model, preprocessor, row_df)
                fig = shap_waterfall_for_row(disease, model, preprocessor, row_df)
                st.plotly_chart(fig, width='stretch')

        level_str, _ = risk_level(prob)
        shap_top_for_pdf = list(shap_contrib.sort_values("abs", ascending=False)[["feature", "shap_value"]].itertuples(index=False, name=None))
        shap_top_for_pdf = [(feat, sv, input_data.get(feat, "—")) for feat, sv in shap_top_for_pdf]
        pdf_bytes = generate_patient_report_pdf(
            disease_label=DISEASE_LABELS[disease], model_name=meta["best_model_name"],
            prob=prob, risk_level_str=level_str, input_data=input_data,
            feature_labels={}, shap_top=shap_top_for_pdf,
            recommendations=recommendations_list,
        )
        st.download_button(
            "📄 Tải Báo Cáo PDF Cho Bệnh Nhân Này", data=pdf_bytes,
            file_name=f"bao_cao_{disease}_{prob*100:.0f}pct.pdf", mime="application/pdf",
        )

        st.markdown("## 🧭 Phân Tích What-if — Thử Điều Chỉnh Một Chỉ Số")
        st.markdown("<p style='color:#5B7590;'>Giữ nguyên mọi yếu tố khác, chỉ thay đổi MỘT chỉ số để xem nguy cơ dự đoán thay đổi thế nào — hữu ích để tư vấn \"nếu giảm BMI xuống X thì nguy cơ còn bao nhiêu?\".</p>", unsafe_allow_html=True)
        whatif_candidates = [f for f in DISEASE_CONFIGS[disease]["numeric_features"] if f in input_data]
        if whatif_candidates:
            wcol1, wcol2 = st.columns([1, 2])
            with wcol1:
                whatif_feature = st.selectbox("Chọn chỉ số:", whatif_candidates, key=f"whatif_feat_{disease}")
                current_val = float(input_data[whatif_feature])
                lo = max(current_val * 0.5, 0.0)
                hi = current_val * 1.5 if current_val > 0 else current_val + 10
                if lo == hi:
                    hi = lo + 1.0
                st.caption(f"Giá trị hiện tại: **{current_val:g}** — mô phỏng trong khoảng [{lo:.1f}, {hi:.1f}]")
            with wcol2:
                whatif_values = np.linspace(lo, hi, 15)
                whatif_probs = []
                for v in whatif_values:
                    row_wi = row_df.copy()
                    row_wi[whatif_feature] = v
                    Xt_wi = transform_to_df(preprocessor, row_wi)
                    whatif_probs.append(model.predict_proba(Xt_wi)[0, 1])

                fig_wi = go.Figure()
                fig_wi.add_trace(go.Scatter(x=whatif_values, y=whatif_probs, mode="lines+markers",
                                             line=dict(color="#1D6FA5", width=3), name="Nguy cơ dự đoán"))
                fig_wi.add_vline(x=current_val, line_dash="dash", line_color="#D1483D",
                                  annotation_text="Giá trị hiện tại")
                fig_wi.update_layout(template=PLOTLY_TEMPLATE, height=360,
                                      xaxis_title=whatif_feature, yaxis_title="Xác suất nguy cơ dự đoán",
                                      yaxis_range=[0, 1], margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_wi, width='stretch')
            st.caption("⚠️ Mô phỏng mang tính minh họa thống kê (giữ mọi yếu tố khác cố định), KHÔNG thay thế tư vấn hoặc phác đồ điều trị y khoa.")
        else:
            st.info("Không có đặc trưng số phù hợp để mô phỏng What-if cho bài toán này.")

        st.markdown("## 🧬 Top bệnh nhân tương tự (Patient Similarity — AutoEncoder Embedding)")
        try:
            similar = find_similar_patients(disease, input_data, k=6)
            cfg = DISEASE_CONFIGS[disease]
            show_cols = [c for c in cfg["numeric_features"] if c in similar.columns][:6] + ["_label", "similarity_score"]
            st.dataframe(similar[show_cols].style.format({"similarity_score": "{:.3f}"}), width='stretch')
            st.caption("`_label` = 1 nghĩa là bệnh nhân tương tự này thuộc nhóm dương tính (mắc bệnh/nguy cơ cao) trong dữ liệu gốc.")
        except Exception as e:
            st.warning(f"Chưa thể truy hồi bệnh nhân tương tự: {e}")

# ===========================================================================
# 2b. SÀNG LỌC KHÔNG CẦN XÉT NGHIỆM (Track A) vs ĐẦY ĐỦ (Track B)
# ===========================================================================
elif menu == "🩸 Sàng Lọc Không Xét Nghiệm":
    st.markdown("<h1>🩸 Mô Hình <span class='gradient-text'>Sàng Lọc — Không Cần Xét Nghiệm Máu</span></h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='caveat-box'>
    <b>Ý tưởng:</b> không phải ai cũng tiếp cận được xét nghiệm máu (cholesterol, glucose, HbA1c).
    Track A huấn luyện lại mô hình chỉ với dữ liệu <b>tự đo/tự khai được</b> (tuổi, BMI, huyết áp đo
    bằng máy tại nhà, câu hỏi lối sống) — dùng làm bước <b>sàng lọc sơ bộ</b>: ai có nguy cơ cao mới
    cần đi xét nghiệm đầy đủ (Track B). Đây là đánh đổi có chủ đích giữa độ chính xác và khả năng
    triển khai ở nơi thiếu điều kiện xét nghiệm (trạm y tế xã, tự sàng lọc tại nhà).
    </div>
    """, unsafe_allow_html=True)

    screening_diseases = _available_screening_diseases()
    if not screening_diseases:
        st.info("Chưa có bệnh nào khai báo lab_features để tạo biến thể sàng lọc.")
    else:
        st.markdown("### So sánh Track A (Sàng lọc) vs Track B (Đầy đủ)")
        comp_rows = []
        skipped = []
        for d in screening_diseases:
            meta_path = os.path.join(MODELS_DIR, f"{d}_screening_best_model_metadata.json")
            if not os.path.exists(meta_path):
                continue
            with open(meta_path, encoding="utf-8") as f:
                sm = json.load(f)
            try:
                auc_a = official_nested_metrics(sm)["roc_auc"]  # Track A — Nested Outer OOF chính thức
            except NestedCVArtifactError:
                skipped.append(DISEASE_LABELS[d])
                continue
            auc_b = sm.get("full_track_official_nested_auc")  # Track B — cùng loại (Nested), không lệch chuẩn
            if auc_b is None:
                skipped.append(DISEASE_LABELS[d])
                continue
            comp_rows.append({
                "Bệnh": DISEASE_LABELS[d],
                "AUC Track B (đầy đủ, Nested)": auc_b,
                "AUC Track A (sàng lọc, Nested)": auc_a,
                "Chênh lệch AUC": auc_b - auc_a,
                "Đặc trưng bị loại (cần xét nghiệm)": ", ".join(sm["excluded_lab_features"]),
            })
        if skipped:
            st.warning(f"⚠️ Bỏ qua (chưa có artifact Nested CV chính thức cho cả 2 track): {', '.join(skipped)}")
        if not comp_rows:
            st.info("Chưa có đủ artifact Nested CV cho cả Track A và Track B để so sánh. Chạy lại train_models.py và train_screening_models.py trước.")
        else:
            comp_df = pd.DataFrame(comp_rows)
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(name="Track B (đầy đủ)", x=comp_df["Bệnh"], y=comp_df["AUC Track B (đầy đủ, Nested)"], marker_color=PRIMARY_DARK))
            fig_comp.add_trace(go.Bar(name="Track A (sàng lọc)", x=comp_df["Bệnh"], y=comp_df["AUC Track A (sàng lọc, Nested)"], marker_color=PRIMARY))
            fig_comp.update_layout(barmode="group", template=PLOTLY_TEMPLATE, **PLOTLY_LAYOUT_DEFAULTS,
                                    title="ROC-AUC (Nested Outer OOF): Track A (sàng lọc) so với Track B (đầy đủ)", yaxis_title="ROC-AUC")
            st.plotly_chart(fig_comp, width='stretch')
            st.dataframe(comp_df.style.format({"AUC Track B (đầy đủ, Nested)": "{:.4f}", "AUC Track A (sàng lọc, Nested)": "{:.4f}", "Chênh lệch AUC": "{:+.4f}"}),
                         width='stretch', hide_index=True)
            st.caption("Cả 2 vế đều là ROC-AUC Nested Outer OOF (cùng phương pháp, không lệch chuẩn so sánh). "
                       "Chênh lệch nhỏ cho thấy bệnh đó sàng lọc tốt mà không cần xét nghiệm; chênh lệch lớn (vd. Đái tháo đường) "
                       "phản ánh đúng thực tế y khoa khi biến xét nghiệm gần như định nghĩa ra bệnh.")

        st.markdown("---")
        st.markdown("### 🩸 Thử dự đoán sàng lọc (không cần nhập kết quả xét nghiệm)")
        disease = st.selectbox("Chọn bài toán:", screening_diseases, format_func=lambda d: DISEASE_LABELS[d], key="screening_disease")
        screening = get_screening_features(disease)
        numeric_s, categorical_s = screening
        model_s = joblib.load(os.path.join(MODELS_DIR, f"{disease}_screening_best_model.pkl"))
        prep_s = joblib.load(os.path.join(MODELS_DIR, f"{disease}_screening_preprocessor.pkl"))

        input_s = {}
        cols = st.columns(3)
        all_screening_fields = numeric_s + categorical_s
        field_widgets = {
            "age_years": lambda: st.slider("Tuổi", 20, 80, 45), "Age": lambda: st.slider("Tuổi", 18, 80, 45),
            "age": lambda: st.slider("Tuổi", 1, 90, 40),
            "height": lambda: st.number_input("Chiều cao (cm)", 120, 210, 165),
            "weight": lambda: st.number_input("Cân nặng (kg)", 30.0, 200.0, 65.0),
            "bmi": lambda: st.number_input("BMI", 12.0, 60.0, 24.0), "BMI": lambda: st.number_input("BMI", 12.0, 80.0, 27.0),
            "ap_hi": lambda: st.number_input("Huyết áp tâm thu (mmHg)", 70, 240, 120),
            "ap_lo": lambda: st.number_input("Huyết áp tâm trương (mmHg)", 40, 180, 80),
            "gender": lambda: st.selectbox("Giới tính", ["Nam", "Nữ"]), "Gender": lambda: st.selectbox("Giới tính", ["male", "female"]),
            "smoke": lambda: 1 if st.checkbox("Hút thuốc") else 0,
            "alco": lambda: 1 if st.checkbox("Uống rượu bia") else 0,
            "active": lambda: 1 if st.checkbox("Vận động thể chất thường xuyên", value=True) else 0,
            "smoking_history": lambda: st.selectbox("Tiền sử hút thuốc", ["never", "No Info", "current", "former", "ever", "not current"]),
            "hypertension": lambda: 1 if st.checkbox("Đang bị tăng huyết áp") else 0,
            "heart_disease": lambda: 1 if st.checkbox("Đang bị bệnh tim") else 0,
            "Pulse": lambda: st.number_input("Nhịp mạch (bpm)", 40, 130, 72),
            "SleepHrsNight": lambda: st.number_input("Giờ ngủ/đêm", 2.0, 12.0, 7.0),
            "Diabetes": lambda: st.selectbox("Đang mắc tiểu đường?", ["No", "Yes"]),
            "Smoke100n": lambda: st.selectbox("Hút thuốc (>100 điếu trong đời)?", ["Non-Smoker", "Smoker"]),
            "PhysActive": lambda: st.selectbox("Vận động thể chất thường xuyên?", ["Yes", "No"]),
            "SleepTrouble": lambda: st.selectbox("Khó ngủ?", ["No", "Yes"]),
            "Race1": lambda: st.selectbox("Chủng tộc (theo phân loại NHANES)", ["White", "Black", "Hispanic", "Mexican", "Asian", "Other"]),
        }
        for i, field in enumerate(all_screening_fields):
            with cols[i % 3]:
                if field in field_widgets:
                    val = field_widgets[field]()
                    if field == "gender":
                        if disease == "cardio":
                            val = 1 if val == "Nữ" else 2
                        elif disease == "diabetes":
                            val = "Female" if val == "Nữ" else "Male"
                    input_s[field] = val

        if st.button("🩸 Dự đoán sàng lọc", width='stretch'):
            validation_errors = validate_patient_input(disease, input_s)
            if validation_errors:
                for err in validation_errors:
                    st.error(f"⚠️ {err}")
                st.stop()

            row_s = pd.DataFrame([input_s])
            Xt_s = transform_to_df(prep_s, row_s)
            prob_s = model_s.predict_proba(Xt_s)[0, 1]

            col_s1, col_s2 = st.columns([1, 1])
            with col_s1:
                st.markdown("### 📊 Kết quả")
                risk_card(prob_s)
                st.caption("Kết quả này dựa trên dữ liệu tự đo/tự khai — nếu nguy cơ Trung bình/Cao, nên đi xét nghiệm đầy đủ để có kết quả chính xác hơn (xem trang 'Dự Đoán & Giải Thích').")
            with col_s2:
                st.markdown("### 🔬 Giải thích (SHAP)")
                with st.spinner("Đang tính SHAP..."):
                    X_bg_s, _ = load_test_sample_screening(disease, n=100)
                    Xt_bg_s = transform_to_df(prep_s, X_bg_s)
                    names_s = get_feature_names(prep_s)
                    explainer_s = get_shap_explainer(model_s, Xt_bg_s)
                    sv_s = explainer_s(Xt_s)
                    vals_s = np.array(sv_s.values)
                    if vals_s.ndim == 3:
                        vals_s = vals_s[:, :, 1]
                    contrib_s = pd.DataFrame({"feature": names_s, "shap_value": vals_s[0]})
                    contrib_s["abs"] = contrib_s["shap_value"].abs()
                    contrib_s = contrib_s.sort_values("abs", ascending=False).head(8).sort_values("shap_value")
                    fig_s = go.Figure(go.Bar(
                        x=contrib_s["shap_value"], y=contrib_s["feature"], orientation="h",
                        marker_color=np.where(contrib_s["shap_value"] > 0, DANGER, SUCCESS),
                    ))
                    fig_s.update_layout(template=PLOTLY_TEMPLATE, **PLOTLY_LAYOUT_DEFAULTS, height=380,
                                        title="Yếu tố ảnh hưởng (Track A — không dùng xét nghiệm máu)",
                                        xaxis_title="Mức đóng góp vào xác suất rủi ro (SHAP value)")
                    st.plotly_chart(fig_s, width='stretch')
                st.caption("Track A vẫn giải thích được dù không dùng xét nghiệm máu — quan trọng nếu triển khai ở trạm y tế xã, nơi cần biết vì sao một người được xếp vào nhóm nguy cơ cao để tư vấn đúng trọng tâm.")

            # Patient Report PDF cho Track A: giữ đúng bộ biến sàng lọc, không chèn biến xét nghiệm.
            level_s, _ = risk_level(prob_s)
            shap_top_s = [(feat, float(sv), input_s.get(feat, "—"))
                          for feat, sv in contrib_s.sort_values("abs", ascending=False)[["feature", "shap_value"]].head(8).itertuples(index=False, name=None)]
            track_a_recs = [
                f"Kết quả sàng lọc: nguy cơ {level_s} ({prob_s*100:.1f}%).",
                "Nếu nguy cơ Trung bình/Cao, nên thực hiện đánh giá đầy đủ và trao đổi với nhân viên y tế.",
                "Duy trì vận động phù hợp, dinh dưỡng cân đối và theo dõi các chỉ số sức khỏe định kỳ.",
            ]
            pdf_a = generate_patient_report_pdf(
                disease_label=DISEASE_LABELS[disease] + " — Track A (Sàng lọc không xét nghiệm)",
                model_name="Track A / " + type(model_s).__name__,
                prob=prob_s, risk_level_str=level_s, input_data=input_s,
                feature_labels={}, shap_top=shap_top_s, recommendations=track_a_recs,
            )
            st.download_button(
                "📄 Tải Patient Report PDF — Track A", data=pdf_a,
                file_name=f"bao_cao_track_a_{disease}_{prob_s*100:.0f}pct.pdf", mime="application/pdf",
                key=f"pdf_track_a_{disease}",
            )

# ===========================================================================
# 2b. COMPOSITE CARDIOMETABOLIC RISK PANEL (Ý TƯỞNG MỚI)
# ===========================================================================
elif menu == "🫀 Bảng Nguy Cơ Chuyển Hóa Tổng Hợp":
    st.markdown("<h1>🫀 Bảng Nguy Cơ <span class='gradient-text'>Chuyển Hóa Tổng Hợp</span></h1>", unsafe_allow_html=True)
    st.warning("⚠️ " + COMPOSITE_LIMITS)
    st.markdown("""
    <div class='caveat-box'>
    <b>Ý tưởng mới:</b> kết hợp CẢ 3 mô hình Track A (Sàng lọc, không xét nghiệm) của Bệnh tim mạch,
    Đái tháo đường, và Tăng huyết áp (NHANES) thành MỘT bảng nguy cơ đa bệnh cho MỘT người, chỉ từ
    các chỉ số không xâm lấn (tuổi, BMI, huyết áp đo bằng máy, lối sống) — không cần xét nghiệm máu
    cho cả 3 bệnh cùng lúc.<br><br>
    <b>Lưu ý phương pháp quan trọng:</b> đây KHÔNG phải 1 mô hình đa đầu ra huấn luyện chung — 3 bộ dữ
    liệu là 3 cohort độc lập (không có bệnh nhân nào xuất hiện ở cả 3 bộ). Đây là việc chạy CÙNG MỘT
    người (bạn) qua 3 mô hình riêng biệt rồi tổng hợp kết quả — hợp lệ về phương pháp vì không trộn dữ
    liệu giữa các cohort. Cơ sở lâm sàng: phân tích đồng mắc (trang "Phân Tích Đồng Mắc") đã xác nhận
    Tăng huyết áp và Đái tháo đường đồng mắc có ý nghĩa thống kê cao trên chính dữ liệu NHANES-derived.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Tuổi", 18, 100, 45, key="cm_age")
        gender = st.selectbox("Giới tính", ["Nam", "Nữ"], key="cm_gender")
        height_cm = st.number_input("Chiều cao (cm)", 130, 220, 165, key="cm_height")
        weight_kg = st.number_input("Cân nặng (kg)", 30, 200, 70, key="cm_weight")
    with c2:
        systolic_bp = st.number_input("Huyết áp tâm thu (mmHg)", 80, 220, 120, key="cm_sbp")
        diastolic_bp = st.number_input("Huyết áp tâm trương (mmHg)", 40, 140, 80, key="cm_dbp")
        sleep_hours = st.slider("Số giờ ngủ / đêm", 3.0, 12.0, 7.0, 0.5, key="cm_sleep")
        pulse = st.number_input("Nhịp tim (nhịp/phút)", 40, 150, 72, key="cm_pulse")
    with c3:
        smoker = st.checkbox("Hút thuốc", key="cm_smoke")
        alcohol = st.checkbox("Uống rượu bia thường xuyên", key="cm_alco")
        physically_active = st.checkbox("Vận động thể chất thường xuyên", value=True, key="cm_active")
        sleep_trouble = st.checkbox("Có vấn đề về giấc ngủ", key="cm_sleeptrouble")

    with st.expander("Tiền sử bệnh đã biết (tự khai, dùng làm đầu vào bổ sung)"):
        d1, d2, d3 = st.columns(3)
        self_hyp = d1.checkbox("Đã từng được chẩn đoán Tăng huyết áp", key="cm_selfhyp")
        self_dia = d2.checkbox("Đã từng được chẩn đoán Đái tháo đường", key="cm_selfdia")
        self_heart = d3.checkbox("Đã từng được chẩn đoán Bệnh tim mạch", key="cm_selfheart")
        race = st.selectbox("Chủng tộc (theo phân loại NHANES, chỉ ảnh hưởng mô hình Tăng huyết áp)",
                             ["White", "Black", "Hispanic", "Mexican", "Other"], key="cm_race")

    if st.button("🔍 Tính Bảng Nguy Cơ Tổng Hợp", type="primary"):
        profile = {
            "age": age, "gender": gender, "height_cm": height_cm, "weight_kg": weight_kg,
            "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp, "smoker": smoker,
            "alcohol": alcohol, "physically_active": physically_active, "sleep_hours": sleep_hours,
            "sleep_trouble": sleep_trouble, "self_report_hypertension": self_hyp,
            "self_report_diabetes": self_dia, "self_report_heart_disease": self_heart,
            "race": race, "pulse": pulse,
        }
        result = compute_composite_risk(profile)

        st.markdown(f"### BMI tính được: **{result['bmi']:.1f}**")
        st.markdown(f"## {result['composite_flag']}")

        cols = st.columns(3)
        for col, disease in zip(cols, ["cardio", "diabetes", "hypertension_nhanes"]):
            p = result["probabilities"][disease]
            level = result["levels"][disease]
            color = {"Thấp": "#2F9E5B", "Trung bình": "#D9A400", "Cao": "#D1483D"}[level]
            with col:
                st.markdown(f"**{COMPOSITE_LABELS_VI[disease]}**")
                fig_g = go.Figure(go.Indicator(
                    mode="gauge+number", value=p * 100, number={"suffix": "%"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.3},
                           "steps": [{"range": [0, 35], "color": "#DCFCE7"}, {"range": [35, 70], "color": "#FEF3C7"}, {"range": [70, 100], "color": "#FEE2E2"}]},
                ))
                fig_g.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=10), template=PLOTLY_TEMPLATE)
                st.plotly_chart(fig_g, width='stretch')

        st.metric("Số bệnh ở mức nguy cơ Cao", f"{result['n_high']}/3")
        st.caption(
            f"P(ít nhất 1 trong 3 bệnh) ước tính = {result['p_at_least_one_independence_assumed']*100:.1f}% "
            "— con số này giả định 3 bệnh độc lập có điều kiện (đơn giản hoá để minh hoạ, KHÔNG phải "
            "kết quả từ 1 mô hình đa biến thật, vì 3 mô hình được huấn luyện độc lập trên 3 cohort khác nhau)."
        )
        if result["n_high"] >= 2:
            st.warning("⚠️ Từ 2 chỉ số trở lên ở mức nguy cơ Cao đồng thời — mô hình gợi ý cân nhắc tầm soát chỉ báo nguy cơ tim–chuyển hóa tổng hợp tổng thể, không chỉ từng bệnh riêng lẻ. Đây là gợi ý dựa trên thống kê, không thay thế chẩn đoán bác sĩ.")


elif menu == "🧬 Bệnh Nhân Tương Tự":
    st.markdown("<h1>🧬 Truy Hồi <span class='gradient-text'>Bệnh Nhân Tương Tự</span></h1>", unsafe_allow_html=True)
    st.warning("⚠️ " + EMBEDDING_LIMITS)
    st.markdown("<p style='color:#5B7590;'>Sử dụng embedding học được từ AutoEncoder (nhánh Deep Learning) để tìm Top-K bệnh nhân có hồ sơ gần nhất trong không gian ẩn 8 chiều.</p>", unsafe_allow_html=True)
    disease = st.selectbox("Chọn bài toán:", _available_embedding_diseases(), format_func=lambda d: DISEASE_LABELS[d], key="sim_disease")
    _, _, _, embeddings, source_df, meta = load_embedding_assets(disease)
    st.caption(f"Chỉ mục Similarity được xây trên {meta['n_samples']:,} bệnh nhân, embedding {meta['embedding_dim']} chiều, MSE tái tạo = {meta['reconstruction_mse']:.4f}.")

    idx = st.number_input(f"Chọn chỉ số bệnh nhân mẫu (0 - {len(source_df)-1}) để làm bệnh nhân truy vấn:", 0, len(source_df) - 1, 0)
    query_row = source_df.iloc[int(idx)]
    cfg = DISEASE_CONFIGS[disease]
    query_dict = {c: query_row[c] for c in cfg["numeric_features"] + cfg["categorical_features"] if c in query_row}

    st.markdown("**Hồ sơ bệnh nhân truy vấn:**")
    st.dataframe(pd.DataFrame([query_dict]), width='stretch')

    if st.button("Tìm bệnh nhân tương tự", width='stretch'):
        similar = find_similar_patients(disease, query_dict, k=11)
        similar = similar.iloc[1:]  # bỏ chính nó (khoảng cách = 0)
        show_cols = cfg["numeric_features"][:6] + ["_label", "similarity_score"]
        st.dataframe(similar[show_cols].style.format({"similarity_score": "{:.3f}"}), width='stretch')

        fig = px.bar(similar.reset_index(), x=similar.index if False else range(len(similar)), y="similarity_score",
                     title="Độ tương đồng (cosine) của Top-10 bệnh nhân gần nhất", template=PLOTLY_TEMPLATE)
        fig.update_xaxes(title="Thứ hạng")
        st.plotly_chart(fig, width='stretch')

# ===========================================================================
# 4. COMORBIDITY
# ===========================================================================
elif menu == "🔗 Phân Tích Đồng Mắc":
    st.markdown("<h1>🔗 Phân Tích <span class='gradient-text'>Đồng Mắc Liên Bệnh</span></h1>", unsafe_allow_html=True)
    within, cross, unified = load_comorbidity()

    st.markdown("### (A) Đồng mắc thật trong nội bộ từng bộ dữ liệu")
    st.markdown("<p style='color:#5B7590;'>Kiểm định Chi-square giữa nhãn bệnh và tiền sử bệnh khác được khai báo sẵn trong cùng bộ dữ liệu.</p>", unsafe_allow_html=True)
    within_df = pd.DataFrame(within)
    st.dataframe(within_df, width='stretch')
    for r in within:
        sig = "✅ có ý nghĩa thống kê (p<0.05)" if r["significant_0.05"] else "❌ KHÔNG có ý nghĩa thống kê"
        st.markdown(f"- **[{r['dataset']}]** {r['so_sanh']}: {r['rate_group_positive']*100:.1f}% so với {r['rate_group_negative']*100:.1f}% — {sig}")

    st.markdown("---")
    st.markdown("### (B) So sánh đặc trưng dùng chung giữa 3 bệnh (mức quần thể)")
    st.markdown("<p style='color:#5B7590;'>Vì 3 bộ dữ liệu là các cohort độc lập (không chung mã bệnh nhân), phần này so sánh xu hướng của cùng một yếu tố nguy cơ (tuổi, BMI, glucose) giữa 3 bệnh, KHÔNG phải ghép nối bệnh nhân thật.</p>", unsafe_allow_html=True)
    st.dataframe(cross, width='stretch')

    feat = st.selectbox("Chọn đặc trưng để trực quan hóa:", ["age", "bmi", "glucose"])
    fig = px.box(unified, x="disease", y=feat, color=unified["positive"].map({0: "Âm tính", 1: "Dương tính"}),
                 template=PLOTLY_TEMPLATE, title=f"Phân phối {feat} theo nhãn bệnh, so sánh giữa 3 bệnh")
    st.plotly_chart(fig, width='stretch')

# ===========================================================================
# 5. MODEL COMPARISON
# ===========================================================================
elif menu == "📊 So Sánh Mô Hình":
    st.markdown("<h1>📊 So Sánh <span class='gradient-text'>Hiệu Năng Mô Hình</span></h1>", unsafe_allow_html=True)
    cmp_diseases = [d for d in DISEASE_CONFIGS if os.path.exists(os.path.join(MODELS_DIR, f"{d}_metrics_comparison.csv"))]
    disease = st.selectbox("Chọn bài toán:", cmp_diseases, format_func=lambda d: DISEASE_LABELS[d], key="cmp_disease")
    metrics_df = load_metrics_csv(disease)
    model, preprocessor, meta = load_model_assets(disease)

    _caption, _pending_msg = official_perf_caption(meta)
    if _caption:
        st.success(f"**Hiệu năng CHÍNH THỨC (unbiased):** {_caption}")
    else:
        st.warning(f"⚠️ Nested CV artifacts not found — {_pending_msg}")

    st.markdown("**Bảng so sánh 5 thuật toán — LEGACY/NON-OFFICIAL (Full-data 5-Fold CV, dùng để CHỌN thuật toán triển khai, KHÔNG phải hiệu năng chính thức của hệ thống — xem banner ở trên):**")
    show_cols = ["Model", "Test Accuracy", "Test Precision", "Test Recall (Sensitivity)", "Test F1-Score", "Pooled OOF ROC-AUC", "Test MCC", "CV F1-Score (Mean)"]
    st.dataframe(metrics_df[show_cols].rename(columns={"Pooled OOF ROC-AUC": "Full-data CV ROC-AUC (non-official)"})
                 .style.highlight_max(subset=["Full-data CV ROC-AUC (non-official)", "Test F1-Score"], color="#0d9488"), width='stretch')

    fig = px.bar(metrics_df, x="Model", y="Pooled OOF ROC-AUC", template=PLOTLY_TEMPLATE,
                 title="ROC-AUC theo mô hình (Full-data CV — dùng để chọn thuật toán, non-official)",
                 labels={"Pooled OOF ROC-AUC": "Full-data CV ROC-AUC (non-official)"},
                 color="Pooled OOF ROC-AUC", color_continuous_scale="Tealgrn")
    st.plotly_chart(fig, width='stretch')

    card_path = os.path.join(REPORTS_DIR, "model_cards", f"{disease}_model_card.md")
    if os.path.exists(card_path):
        with st.expander("📋 Xem Model Card đầy đủ (chuẩn hoá theo Model Cards for Model Reporting)"):
            with open(card_path, encoding="utf-8") as f:
                st.markdown(f.read())

    if disease == "hypertension":
        st.markdown("""
        <div class='caveat-box'>
        ⚠️ Toàn bộ 5 mô hình đều cho ROC-AUC ≈ 0.50 (tương đương đoán ngẫu nhiên). Kết hợp với
        kiểm tra Label Validity (nhãn không nhất quán với huyết áp đo và đặc trưng trong cùng
        bộ dữ liệu), có cơ sở xác nhận nhãn trong tập dữ liệu Tăng huyết áp (Kaggle) này không
        chứa tín hiệu dự đoán đáng tin cậy (chưa xác minh nguồn gốc nên không suy đoán cơ chế sinh nhãn).
        Đây là hạn chế cần nêu rõ trong báo cáo, KHÔNG nên trình bày như một mô hình dự đoán đáng tin cậy.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Ma trận nhầm lẫn (mô hình tốt nhất — Nested Outer OOF, chính thức)")
    cm = np.array(meta.get("official_performance", {}).get("Confusion Matrix", meta["metrics"]["Confusion Matrix"]))
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Teal",
                        labels=dict(x="Dự đoán", y="Thực tế", color="Số ca"),
                        x=["Âm tính", "Dương tính"], y=["Âm tính", "Dương tính"], template=PLOTLY_TEMPLATE)
    st.plotly_chart(fig_cm, width='stretch')

    st.markdown("### SHAP Summary (giải thích toàn cục)")
    with st.spinner("Đang tính SHAP trên mẫu dữ liệu..."):
        X_sample, _ = load_test_sample(disease, n=200)
        Xt_sample = transform_to_df(preprocessor, X_sample)
        names = get_feature_names(preprocessor)
        explainer = get_shap_explainer(model, Xt_sample[:50])
        sv = explainer(Xt_sample)
        vals = np.array(sv.values)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        mean_abs = np.abs(vals).mean(axis=0)
        imp_df = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).head(15)
        fig_shap = px.bar(imp_df.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h",
                           template=PLOTLY_TEMPLATE, title="Top 15 đặc trưng quan trọng nhất (mean |SHAP value|)")
        st.plotly_chart(fig_shap, width='stretch')

# ===========================================================================
# 5b. ĐÁNH GIÁ CHUYÊN SÂU (Calibration, Error Analysis, McNemar, Incremental/Staged Ablation, Benchmark)
# ===========================================================================
elif menu == "🔬 Đánh Giá Chuyên Sâu":
    st.markdown("<h1>🔬 Đánh Giá <span class='gradient-text'>Chuyên Sâu & Đối Chiếu</span></h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='caveat-box'>
    Trang này trả lời câu hỏi quan trọng nhất của hội đồng phản biện: <b>"Tại sao nên tin rằng
    mô hình này thực sự tốt?"</b> — bằng các nội dung: độ tin cậy của xác suất dự đoán (Calibration
    + Brier Score), mô hình sai nhiều ở nhóm nào (Error Analysis), 2 mô hình tốt nhất có thực sự
    khác nhau về mặt thống kê không (McNemar Test + DeLong Test), hiệu năng trên lớp thiểu số
    (Precision-Recall Curve), từng thành phần đóng góp bao nhiêu (Incremental/Staged Ablation), tương tác giữa
    các đặc trưng (SHAP Interaction), và mô hình đứng ở đâu so với các nghiên cứu đã công bố (Benchmark).
    </div>
    """, unsafe_allow_html=True)

    adv = load_advanced_eval()
    adv_diseases = [d for d in DISEASE_CONFIGS if d in adv]
    disease = st.selectbox("Chọn bài toán:", adv_diseases, format_func=lambda d: DISEASE_LABELS[d], key="adv_disease")
    d_eval = adv[disease]

    st.markdown("## 1️⃣ Calibration Curve & Brier Score")
    st.markdown("<p style='color:#5B7590;'>Nếu đường cong bám sát đường chéo (45°), xác suất mô hình dự đoán ra là đáng tin cậy — vd. trong số các ca được dự đoán 80% nguy cơ, thực tế cũng khoảng 80% mắc bệnh.</p>", unsafe_allow_html=True)
    calib = d_eval["calibration"]
    c1, c2 = st.columns([2, 1])
    with c1:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=calib["mean_predicted_prob"], y=calib["fraction_of_positives"],
                                      mode="lines+markers", name="Mô hình", line=dict(color="#1D6FA5", width=3)))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hiệu chỉnh hoàn hảo",
                                      line=dict(color="#5B7590", dash="dash")))
        fig_cal.update_layout(template=PLOTLY_TEMPLATE, title="Calibration Curve",
                               xaxis_title="Xác suất dự đoán trung bình", yaxis_title="Tỉ lệ thực tế mắc bệnh", height=380)
        st.plotly_chart(fig_cal, width='stretch')
    with c2:
        st.metric("Brier Score", f"{calib['brier_score']:.4f}", help="Càng gần 0 càng tốt; 0.25 = mức đoán ngẫu nhiên 50/50")
        st.caption(calib["interpretation"])

    st.markdown("## 2️⃣ Error Analysis theo phân nhóm")
    err = d_eval["error_analysis"]
    ec1, ec2 = st.columns(2)
    with ec1:
        st.markdown("**Theo nhóm tuổi:**")
        if err["by_age_group"]:
            st.dataframe(pd.DataFrame(err["by_age_group"]).style.format({"accuracy": "{:.3f}", "fn_rate": "{:.3f}"}), width='stretch')
    with ec2:
        st.markdown("**Theo nhóm BMI:**")
        if err["by_bmi_group"]:
            st.dataframe(pd.DataFrame(err["by_bmi_group"]).style.format({"accuracy": "{:.3f}", "fn_rate": "{:.3f}"}), width='stretch')
    st.caption("`fn_rate` = tỉ lệ bỏ sót bệnh nhân thực sự có bệnh (False Negative Rate) trong nhóm đó — chỉ số quan trọng hơn accuracy trong bối cảnh y tế.")
    for note in err.get("clinical_interpretation", []):
        st.info(note)

    st.markdown("## 3️⃣ Kiểm định thống kê — McNemar Test")
    st.warning("⚠️ **EXPLORATORY.** Cặp mô hình được chọn từ chính OOF dùng để kiểm định và các dự đoán OOF đến từ mô hình có tập huấn luyện chồng lấn; "
               "p-value có thể quá nhỏ. Kiểm định xác nhận (Nadeau-Bengio + Holm, cặp định nghĩa trước) nằm ở mục 3.4b.")
    mc = d_eval["mcnemar"]
    mcol1, mcol2, mcol3 = st.columns(3)
    mcol1.metric("So sánh", f"{mc['best_model']} vs {mc['second_model']}")
    mcol2.metric("McNemar statistic", f"{mc['mcnemar_statistic']:.3f}")
    mcol3.metric("p-value", f"{mc['p_value']:.4f}", delta="Có ý nghĩa" if mc["significant_0.05"] else "Không có ý nghĩa")
    st.info(mc["interpretation"])

    st.markdown("### 3.1 DeLong Test — so sánh trực tiếp 2 giá trị AUC")
    st.markdown("<p style='color:#5B7590;'>McNemar ở trên chỉ so sánh nhãn dự đoán tại 1 ngưỡng cố định (0,5). DeLong so sánh dựa trên TOÀN BỘ đường cong ROC — kiểm định chuẩn mực hơn cho câu hỏi \"AUC A có thực sự khác AUC B không?\".</p>", unsafe_allow_html=True)
    dl = d_eval.get("delong")
    if dl:
        dcol1, dcol2, dcol3 = st.columns(3)
        dcol1.metric("So sánh", f"{dl['best_model']} vs {dl['second_model']}")
        dcol2.metric("Chênh lệch AUC", f"{dl['auc_difference']:+.4f}")
        dcol3.metric("p-value (DeLong)", f"{dl['p_value']:.4f}", delta="Có ý nghĩa" if dl["significant_0.05"] else "Không có ý nghĩa")
        st.info(dl["interpretation"])

    st.markdown("### 3.2 Precision-Recall Curve & Average Precision")
    st.markdown("<p style='color:#5B7590;'>Bổ sung cho ROC-AUC, đặc biệt quan trọng vì dữ liệu mất cân bằng nhãn (số ca dương tính là thiểu số) — ROC-AUC có thể \"lạc quan giả\" trong tình huống này.</p>", unsafe_allow_html=True)
    prc = d_eval.get("pr_curve")
    if prc:
        pcol1, pcol2 = st.columns([2, 1])
        with pcol1:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=prc["recall"], y=prc["precision"], mode="lines",
                                         name="Mô hình", line=dict(color="#1D6FA5", width=3), fill="tozeroy"))
            fig_pr.add_hline(y=prc["baseline_positive_rate"], line_dash="dash", line_color="#5B7590",
                              annotation_text="Baseline (đoán ngẫu nhiên)")
            fig_pr.update_layout(template=PLOTLY_TEMPLATE, title="Precision-Recall Curve",
                                  xaxis_title="Recall", yaxis_title="Precision", height=380)
            st.plotly_chart(fig_pr, width='stretch')
        with pcol2:
            st.metric("Average Precision", f"{prc['average_precision']:.4f}")
            st.metric("Baseline (tỉ lệ dương tính)", f"{prc['baseline_positive_rate']:.4f}")
            if prc.get("lift_over_baseline"):
                st.metric("Gấp bao nhiêu lần ngẫu nhiên", f"{prc['lift_over_baseline']:.1f}×")
        st.caption(prc["interpretation"])

    st.markdown("### 3.3 Nested Stratified 5-Fold Cross-Validation — phương pháp đánh giá CHÍNH THỨC")
    st.markdown("<p style='color:#5B7590;'>Đây là phương pháp đánh giá CHÍNH THỨC của toàn bộ đề tài: với mỗi outer fold, thuật toán được CHỌN bằng inner CV chỉ trên phần train của fold đó (chưa từng thấy outer test), sau đó refit và dự đoán trên outer test — lặp lại cho 5 outer fold sao cho MỌI bệnh nhân đều được dự đoán đúng 1 lần bởi 1 quy trình chưa từng thấy họ, kể cả ở bước CHỌN thuật toán. Mô hình triển khai cuối cùng sau đó được chọn (bằng CV riêng trên 100% dữ liệu, không phải ước lượng chính thức) và refit trên 100% dữ liệu.</p>", unsafe_allow_html=True)
    cv5 = d_eval.get("cross_validation_5fold")
    if cv5:
        cv_df = pd.DataFrame(cv5["outer_fold_results"])
        vcol1, vcol2 = st.columns([2, 1])
        with vcol1:
            fig_cv = go.Figure(go.Bar(x=cv_df["outer_fold"].astype(str), y=cv_df["outer_auc"], marker_color="#1D6FA5",
                                       text=[f"{v:.4f}" for v in cv_df["outer_auc"]], textposition="outside"))
            fig_cv.add_hline(y=cv5["mean_outer_roc_auc"], line_dash="dash", line_color="#D1483D",
                              annotation_text=f"Trung bình = {cv5['mean_outer_roc_auc']:.4f}")
            fig_cv.update_layout(template=PLOTLY_TEMPLATE, height=360,
                                  title=f"ROC-AUC theo từng outer fold (thuật toán được chọn riêng mỗi fold: {', '.join(cv_df['selected_model'].unique())})",
                                  xaxis_title="Outer Fold", yaxis_title="ROC-AUC", margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_cv, width='stretch')
        with vcol2:
            st.metric("ROC-AUC (mean ± std giữa outer fold)", f"{cv5['mean_outer_roc_auc']:.4f} ± {cv5['std_outer_roc_auc']:.4f}")
            st.metric("AUC gộp Nested Outer OOF (con số CHÍNH THỨC)", f"{cv5['nested_outer_roc_auc_pooled']:.4f}")
            st.metric("Số outer fold", f"{cv5['outer_splits']}")
        st.dataframe(cv_df[["outer_fold", "selected_model", "outer_auc", "outer_average_precision", "outer_brier_score"]]
                     .style.format({"outer_auc": "{:.4f}", "outer_average_precision": "{:.4f}", "outer_brier_score": "{:.4f}"}),
                     width='stretch', hide_index=True)
        st.caption("Cột 'selected_model' cho thấy thuật toán nào thắng inner CV ở TỪNG outer fold — có thể khác nhau giữa các fold, đó là điều bình thường và chính là điều Nested CV đo lường: hiệu năng của CẢ quy trình chọn mô hình, không phải của 1 thuật toán cố định.")
        if cv5["std_outer_roc_auc"] < 0.05:
            st.success(cv5["interpretation"])
        else:
            st.warning(cv5["interpretation"])

    st.markdown("### 3.4 Conditional OOF Bootstrap Confidence Interval — AUC, Brier Score, F1-Score")
    st.markdown("<p style='color:#5B7590;'>Thay vì chỉ báo cáo 1 con số điểm, resample có hoàn lại 1000 lần trên toàn bộ dữ liệu Out-Of-Fold (KHÔNG phải một tập test riêng) để ước lượng khoảng dao động thực sự của kết quả. Cả 3 chỉ số dùng chung một bộ chỉ số resample mỗi lần lặp, cho phép so sánh trực tiếp mức độ chắc chắn giữa các chỉ số.</p>", unsafe_allow_html=True)
    boot_ci = d_eval.get("bootstrap_ci")
    if boot_ci:
        bcol1, bcol2, bcol3 = st.columns(3)
        bcol1.metric("ROC-AUC (95% CI)", f"{boot_ci['auc_point']:.4f}", f"±{(boot_ci['auc_ci_upper']-boot_ci['auc_ci_lower'])/2:.4f}")
        bcol1.caption(boot_ci["auc_summary_str"])
        bcol2.metric("Brier Score (95% CI)", f"{boot_ci['brier_point']:.4f}", f"±{(boot_ci['brier_ci_upper']-boot_ci['brier_ci_lower'])/2:.4f}", delta_color="inverse")
        bcol2.caption(boot_ci["brier_summary_str"])
        bcol3.metric("F1-Score (95% CI)", f"{boot_ci['f1_point']:.4f}", f"±{(boot_ci['f1_ci_upper']-boot_ci['f1_ci_lower'])/2:.4f}")
        bcol3.caption(boot_ci["f1_summary_str"])
        st.caption(f"Dựa trên {boot_ci['n_bootstrap']} lần resample TRÊN XÁC SUẤT OUT-OF-FOLD, khoảng tin cậy {boot_ci['ci_level']*100:.0f}%. "
                   "⚠️ Đây là khoảng tin cậy CÓ ĐIỀU KIỆN trên bộ dự đoán OOF đã sinh ra; KHÔNG phản ánh biến thiên do chia fold/chọn mô hình/huấn luyện. "
                   "Xem 3.4b cho đánh giá biến thiên của quy trình.")

    st.markdown("### 3.4b Repeated Nested CV — biến thiên của toàn bộ quy trình (Nadeau-Bengio)")
    rcv = load_repeated_cv_summary(disease, "research_strict_v3")
    rcv_mode_label = "strict_v3 (V6, 5×5×3×5)"
    if not (rcv and rcv.get("repeats_completed")):
        rcv = load_repeated_cv_summary(disease, "research")
        rcv_mode_label = "research (legacy_v2)"
    if rcv and rcv.get("repeats_completed"):
        m_ = rcv["nested_selected_model_metrics"]["roc_auc"]
        r1_, r2_, r3_ = st.columns(3)
        r1_.metric("ROC-AUC (trung bình fold)", f"{m_['fold_level_mean']:.4f}")
        r2_.metric("CI 95% hiệu chỉnh", f"[{m_['corrected_ci_lower']:.4f}, {m_['corrected_ci_upper']:.4f}]")
        r3_.metric("Repeats hoàn thành", f"{rcv['repeats_completed']}/{rcv['repeats_planned']}")
        st.caption(rcv["ci_method"] + f" Cấu hình: {rcv_mode_label}. Nguồn: reports/experiments/repeated_nested_cv/.")
        comps = rcv.get("paired_comparisons_vs_reference") or []
        if comps:
            cdf = pd.DataFrame([{"Mô hình A": c["model_a"], "vs": c["model_b"], "Chênh AUC (A−B)": round(c["mean_diff"], 4),
                                 "CI 95% [hiệu chỉnh]": f"[{c['ci_lower']:.4f}, {c['ci_upper']:.4f}]",
                                 "p (NB)": round(c["p_value"], 4), "p (Holm)": round(c["p_value_holm"], 4)} for c in comps])
            st.dataframe(cdf, hide_index=True, width='stretch')
            st.caption("Cặp so sánh định nghĩa trước: mỗi mô hình phức tạp vs LogisticRegression; hiệu chỉnh Holm trong từng dataset. "
                       "Chỉ có hiệu lực trong phạm vi dữ liệu này.")
    else:
        st.info("NOT COMPLETED: chưa có kết quả Repeated Nested CV (research) cho bài toán này.")

    nb_sim = load_experiment_json("stat_validation", "nb_ci_coverage_sim.json")
    gcv = load_experiment_json("group_cv", "summary.json")
    if nb_sim or gcv:
        with st.expander("📐 Kiểm chứng phương pháp thống kê (V3): Mô phỏng NB CI & Group CV"):
            if nb_sim:
                st.markdown("**Mô phỏng Monte Carlo độ bao phủ CI 95% (mục tiêu = 0.95):**")
                sim_rows = [{"n": s["n"], "n_sim": s["n_sim"], "Naive CI cov": s["naive_ci"]["empirical_coverage"],
                             "NB CI cov": s["nadeau_bengio_ci"]["empirical_coverage"],
                             "Naive width": s["naive_ci"]["mean_width"], "NB width": s["nadeau_bengio_ci"]["mean_width"]}
                            for s in nb_sim.get("simulations", [])]
                if sim_rows:
                    st.dataframe(pd.DataFrame(sim_rows).round(3), hide_index=True, width='stretch')
            if gcv:
                st.markdown("**StratifiedKFold vs StratifiedGroupKFold (nhóm theo vector đặc trưng trùng):**")
                g_rows = [{"dataset": r["disease"], "track": r["track"], "dup_frac": r["duplicate_feature_frac"],
                           "Std OOF AUC": r["stratified_kfold"]["oof_auc"], "Group OOF AUC": r["stratified_group_kfold"]["oof_auc"],
                           "Delta": r["delta_oof_auc_group_minus_std"]} for r in gcv.get("results", [])]
                if g_rows:
                    st.dataframe(pd.DataFrame(g_rows).round(4), hide_index=True, width='stretch')

    st.markdown("### 3.5 Split Conformal Prediction — tập dự đoán (Train → Calibration → Independent Test)")
    st.markdown("<p style='color:#5B7590;'>Quy trình: mô hình + tiền xử lý chỉ fit trên TRAIN; q_hat được tính (quantile hữu hạn mẫu) CHỈ trên CALIBRATION; sau đó mô hình và q_hat được đóng băng và coverage được đo trên TEST độc lập. Đảm bảo lý thuyết (marginal coverage ≥ mục tiêu) chỉ đúng khi dữ liệu mới exchangeable với tập calibration — KHÔNG đảm bảo cho bệnh nhân/quần thể khác, và KHÔNG đảm bảo theo từng lớp.</p>", unsafe_allow_html=True)
    sc_res = load_split_conformal_results(disease)
    if sc_res:
        te = sc_res["independent_test"]
        c1_, c2_, c3_, c4_ = st.columns(4)
        c1_.metric("Coverage mục tiêu", f"{sc_res['target_coverage']*100:.0f}%")
        c2_.metric("Calibration coverage", f"{sc_res['calibration_coverage']*100:.1f}%", help="Đo trên tập đã dùng để tính q_hat ⇒ gần như theo thiết kế, KHÔNG phải kiểm chứng.")
        lo_, hi_ = te["coverage_clopper_pearson_95"]
        c3_.metric("Independent-test coverage", f"{te['coverage']*100:.1f}%", help=f"Clopper-Pearson 95%: [{lo_*100:.1f}%, {hi_*100:.1f}%], n_test={te['n']:,}")
        c4_.metric("Mean prediction-set size", f"{te['mean_set_size']:.2f}")
        d1_, d2_, d3_ = st.columns(3)
        d1_.metric("% singleton (1 nhãn)", f"{te['frac_singleton']*100:.1f}%")
        d2_.metric("% uncertain {0,1}", f"{te['frac_uncertain']*100:.1f}%")
        d3_.metric("% empty {}", f"{te['frac_empty']*100:.1f}%", help="Loại RIÊNG, không gộp vào 'âm tính' hay 'không chắc chắn'")
        fig_conf = go.Figure(go.Pie(
            labels=["Singleton (1 nhãn)", "Uncertain {0,1}", "Empty {}"],
            values=[te["frac_singleton"], te["frac_uncertain"], te["frac_empty"]],
            marker_colors=["#2F9E5B", "#D9A400", "#B23A48"], hole=0.4))
        fig_conf.update_layout(template=PLOTLY_TEMPLATE, height=300, title="Cơ cấu tập dự đoán trên TEST độc lập",
                               margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_conf, width='stretch')
        st.caption(f"Coverage theo lớp (test): dương tính = {te['coverage_class_positive']*100:.1f}% (n={te['n_class_positive']:,}); "
                   f"âm tính = {te['coverage_class_negative']*100:.1f}% (n={te['n_class_negative']:,}). "
                   f"Thuật toán: {sc_res['algorithm']} (chọn chỉ trên train). q_hat={sc_res['q_hat']:.4f}. Chia dữ liệu: "
                   f"{sc_res['n_train']:,}/{sc_res['n_calibration']:,}/{sc_res['n_test']:,}, seed {sc_res['split_seed']}. "
                   f"Nguồn: reports/experiments/split_conformal/ ({sc_res['timestamp_utc']}).")
        rs = sc_res["repeated_random_splits"]
        st.caption(f"Biến thiên qua {rs['n_splits']} lần chia ngẫu nhiên khác (thuật toán cố định): coverage trung bình {rs['coverage_mean']*100:.1f}% "
                   f"(SD {rs['coverage_sd']*100:.2f}%, min–max {rs['coverage_min']*100:.1f}–{rs['coverage_max']*100:.1f}%).")
        ex = sc_res["exchangeability_checks"]
        st.caption(f"Kiểm tra calibration vs test: AUC domain-classifier = {ex['calibration_vs_test_domain_classifier_auc']:.3f} (≈0.5 ⇒ không phát hiện khác biệt), "
                   f"KS p = {ex['ks_p_value']:.3f}. {ex['note']}")
        mon = sc_res.get("mondrian")
        if mon:
            mte = mon["independent_test"]
            st.markdown(f"**Class-conditional (Mondrian) Split Conformal (V3):** `q_hat_0={mon['q_hat_class_0']:.4f}`, `q_hat_1={mon['q_hat_class_1']:.4f}` → "
                        f"Test coverage: tổng **{mte['coverage']*100:.1f}%**, lớp dương **{mte['coverage_class_positive']*100:.1f}%**, "
                        f"lớp âm **{mte['coverage_class_negative']*100:.1f}%** (mean size {mte['mean_set_size']:.2f}, empty {mte['frac_empty']*100:.1f}%).")
    else:
        st.info("Chưa có kết quả Split Conformal cho bài toán này (`python src/split_conformal.py`).")
    conformal = d_eval.get("conformal_prediction")
    if conformal:
        with st.expander("⚠️ EXPLORATORY (kết quả cũ) — OOF-based conformal-style, KHÔNG độc lập"):
            st.markdown("q_hat và coverage được tính trên **cùng** các xác suất OOF nên độ phủ ≈ mục tiêu gần như theo thiết kế; "
                        "**không** dùng làm bằng chứng coverage. Giữ lại để đối chiếu lịch sử.")
            st.write({k: conformal[k] for k in ["alpha", "q_hat", "empirical_coverage", "pct_uncertain", "pct_empty"] if k in conformal})

    st.markdown("## 4️⃣ Incremental/Staged Ablation — đóng góp từng thành phần (cộng dần theo giai đoạn)")
    ablation = d_eval["ablation"]["stages"]
    ab_df = pd.DataFrame(ablation)
    fig_ab = go.Figure(go.Bar(x=ab_df["roc_auc"], y=ab_df["stage"], orientation="h", marker_color="#1D6FA5"))
    fig_ab.update_layout(template=PLOTLY_TEMPLATE, height=350, title="ROC-AUC tăng dần theo từng thành phần được thêm vào",
                          xaxis_title="ROC-AUC", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_ab, width='stretch')
    st.dataframe(ab_df.style.format({"roc_auc": "{:.4f}"}), width='stretch')

    st.markdown("## 5️⃣ Fairness Analysis — công bằng giữa các nhóm bệnh nhân")
    fairness = d_eval["fairness"]
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        st.markdown("**Theo giới tính:**")
        if fairness["by_gender"]:
            gdf = pd.DataFrame(fairness["by_gender"])[["group", "n", "accuracy", "tpr_recall", "fpr", "selection_rate"]]
            st.dataframe(gdf.style.format({"accuracy": "{:.3f}", "tpr_recall": "{:.3f}", "fpr": "{:.3f}", "selection_rate": "{:.3f}"}), width='stretch', hide_index=True)
    with fcol2:
        st.markdown("**Theo nhóm tuổi:**")
        if fairness["by_age_group"]:
            adf = pd.DataFrame(fairness["by_age_group"])[["group", "n", "accuracy", "tpr_recall", "fpr", "selection_rate"]]
            st.dataframe(adf.style.format({"accuracy": "{:.3f}", "tpr_recall": "{:.3f}", "fpr": "{:.3f}", "selection_rate": "{:.3f}"}), width='stretch', hide_index=True)

    m1, m2 = st.columns(2)
    if fairness.get("equal_opportunity_diff") is not None:
        m1.metric("Equal Opportunity Diff (giới tính)", f"{fairness['equal_opportunity_diff']:.3f}", help="Chênh lệch Recall giữa nhóm giới tính — càng gần 0 càng công bằng")
    if fairness.get("demographic_parity_diff") is not None:
        m2.metric("Demographic Parity Diff (giới tính)", f"{fairness['demographic_parity_diff']:.3f}", help="Chênh lệch tỉ lệ được dự đoán dương tính giữa nhóm giới tính")
    st.info(fairness["fairness_flag"])
    st.caption(fairness["interpretation"])

    st.markdown("### 5.1 Fairness Mitigation — FPR Disparity Reduction (hiệu chỉnh ngưỡng theo nhóm, đề xuất)")
    st.markdown("<p style='color:#5B7590;'>Thử nghiệm hiệu chỉnh ngưỡng quyết định riêng theo từng nhóm giới tính (thay vì dùng chung 0,5) để giảm chênh lệch đối xử. Ngưỡng được TÌM và ĐÁNH GIÁ bằng Nested Stratified 5-Fold CV — mỗi fold, ngưỡng chỉ được xác định trên phần dữ liệu 'fit', rồi đánh giá trên phần 'eval' độc lập chưa từng thấy — tránh lạc quan hoá kết quả.</p>", unsafe_allow_html=True)
    fair_mitigation = d_eval.get("fairness_mitigation")
    if fair_mitigation:
        fm_rows = []
        for label, key in [("FPR Gap", "fpr_gap"), ("Demographic Parity Gap", "selection_rate_gap"), ("Equal Opportunity (TPR) Gap", "tpr_gap")]:
            fm_rows.append({
                "Chỉ số": label,
                "Trước (ngưỡng 0,5)": f"{fair_mitigation['before'][key]:.4f} ± {fair_mitigation['before'][key+'_std']:.4f}",
                "Sau (ngưỡng theo nhóm)": f"{fair_mitigation['after'][key]:.4f} ± {fair_mitigation['after'][key+'_std']:.4f}",
            })
        st.dataframe(pd.DataFrame(fm_rows), width='stretch', hide_index=True)
        thresh_str = ", ".join(f"{g}={v:.3f}" for g, v in fair_mitigation["per_group_thresholds"].items())
        st.caption(f"Ngưỡng triển khai theo nhóm (trung bình qua {fair_mitigation['n_folds_used']} fold): {thresh_str}")
        if fair_mitigation["after"]["fpr_gap"] < fair_mitigation["before"]["fpr_gap"]:
            st.success(f"✅ Giảm FPR Gap từ {fair_mitigation['before']['fpr_gap']:.4f} xuống {fair_mitigation['after']['fpr_gap']:.4f}.")
        else:
            st.info("ℹ️ Chênh lệch trước đó đã nhỏ — hiệu chỉnh ngưỡng không cải thiện thêm đáng kể ở bệnh này (không phải mọi trường hợp đều cần/hưởng lợi từ mitigation).")
        st.caption(fair_mitigation["caveat"])
    else:
        st.info("Bệnh này không có cột giới tính để thực hiện Fairness Mitigation.")

    st.markdown("## 6️⃣ Robustness Analysis — ổn định khi dữ liệu bị nhiễu (đọc theo ΔAUC, không phải AUC tuyệt đối)")
    robustness = d_eval["robustness"]
    rob_df = pd.DataFrame(robustness["noise_robustness"])
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        fig_rob = px.line(rob_df, x="noise_level_pct", y="roc_auc", markers=True, template=PLOTLY_TEMPLATE,
                           title=f"ROC-AUC khi thêm nhiễu Gauss (baseline in-sample={robustness['baseline_auc']:.4f}, OOF độc lập={robustness['oof_auc_reference']:.4f})")
        fig_rob.update_layout(xaxis_title="Mức nhiễu (% độ lệch chuẩn mỗi đặc trưng)", yaxis_title="ROC-AUC")
        st.plotly_chart(fig_rob, width='stretch')
    with rcol2:
        fig_delta = px.bar(rob_df, x="noise_level_pct", y="delta_auc_from_baseline", template=PLOTLY_TEMPLATE,
                            title="ΔAUC so với baseline — chỉ số ƯU TIÊN đọc")
        fig_delta.update_layout(xaxis_title="Mức nhiễu (% độ lệch chuẩn mỗi đặc trưng)", yaxis_title="ΔAUC (baseline - AUC)")
        st.plotly_chart(fig_delta, width='stretch')
    st.info(robustness["robustness_flag"])
    st.caption(robustness["interpretation"])

    st.markdown("## 7️⃣ SHAP Interaction — tương tác giữa 2 đặc trưng")
    st.markdown("<p style='color:#5B7590;'>SHAP thông thường (mục Giải Thích) chỉ cho biết từng đặc trưng riêng lẻ quan trọng thế nào. SHAP Interaction đi xa hơn: ảnh hưởng của đặc trưng A lên nguy cơ có THAY ĐỔI tùy theo giá trị của đặc trưng B hay không (vd. BMI × Tuổi).</p>", unsafe_allow_html=True)
    shap_int = d_eval.get("shap_interaction")
    if shap_int and shap_int.get("supported"):
        pairs_df = pd.DataFrame(shap_int["top_pairs"], columns=["Đặc trưng A", "Đặc trưng B", "Giá trị tương tác"])
        fig_int = go.Figure(go.Bar(
            x=pairs_df["Giá trị tương tác"],
            y=[f"{a} × {b}" for a, b in zip(pairs_df["Đặc trưng A"], pairs_df["Đặc trưng B"])],
            orientation="h", marker_color="#1D6FA5",
        ))
        fig_int.update_layout(template=PLOTLY_TEMPLATE, height=350,
                               title="Top cặp đặc trưng có tương tác mạnh nhất (|SHAP interaction| trung bình)",
                               xaxis_title="Giá trị tương tác trung bình", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_int, width='stretch')
        st.info(shap_int["interpretation"])
    else:
        st.warning(shap_int["interpretation"] if shap_int else "Chưa có dữ liệu SHAP Interaction cho bệnh này.")

    st.markdown("## 8️⃣ Model Diagnostics — Data Leakage / Overfitting / Underfitting")
    st.markdown("<p style='color:#5B7590;'>Kiểm tra chuẩn cho mọi mô hình dưới phương pháp 5-Fold CV: (1) dữ liệu có bị trùng lặp bản ghi không, (2) mô hình có \"học vẹt\" (overfitting: AUC in-sample cao hơn hẳn AUC Out-Of-Fold) không, (3) mô hình có học được gì không (underfitting).</p>", unsafe_allow_html=True)
    diag = load_model_diagnostics()
    diag_rows = [d for d in diag["model_diagnostics"] if d["disease"] == disease]
    if diag_rows:
        ddf = pd.DataFrame(diag_rows)[["track", "model", "auc_train", "auc_test", "gap_train_minus_test", "verdict"]]
        ddf.columns = ["Track", "Mô hình", "AUC (in-sample)", "AUC (Out-Of-Fold)", "Gap (in-sample − OOF)", "Kết luận"]
        st.dataframe(ddf.style.format({"AUC (in-sample)": "{:.4f}", "AUC (Out-Of-Fold)": "{:.4f}", "Gap (in-sample − OOF)": "{:+.4f}"}), width='stretch', hide_index=True)
        for d in diag_rows:
            lk = d["leakage"]
            st.caption(f"**Track {d['track']}** — Duplicate check: {lk['status']} "
                       f"(trùng lặp tổ hợp đặc trưng trong toàn bộ dữ liệu: {lk['approx_cross_duplicate_pct']}%). {lk['note']}")
        if any(d["overfit_flag"] for d in diag_rows):
            st.warning("⚠️ Ít nhất 1 track có dấu hiệu overfitting (Gap AUC in-sample − Out-Of-Fold > 0,05). Với Hypertension (Kaggle/NHANES), nguyên nhân là mô hình cây quyết định linh hoạt khớp theo nhiễu trong dữ liệu — nhất quán với phát hiện nhãn thiếu tín hiệu/cỡ mẫu nhỏ, không phải lỗi cấu hình.")
    else:
        st.info("Chưa có dữ liệu chẩn đoán cho bệnh này.")

    st.markdown("## 🩺 Decision Curve Analysis (DCA)")
    st.markdown("<p style='color:#5B7590;'>Trả lời câu hỏi lâm sàng thực tế: ở ngưỡng nguy cơ nào thì DÙNG mô hình này thực sự tốt hơn 2 chiến lược cực đoan — can thiệp cho TẤT CẢ mọi người, hoặc KHÔNG can thiệp cho ai cả?</p>", unsafe_allow_html=True)
    dca = d_eval.get("decision_curve")
    if dca:
        dca_df = pd.DataFrame(dca["curves"])
        fig_dca = go.Figure()
        fig_dca.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["net_benefit_model"], name="Mô hình", line=dict(color=PRIMARY, width=3)))
        fig_dca.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["net_benefit_all"], name="Treat All (can thiệp mọi người)", line=dict(color=WARNING, dash="dash")))
        fig_dca.add_trace(go.Scatter(x=dca_df["threshold"], y=dca_df["net_benefit_none"], name="Treat None (không can thiệp ai)", line=dict(color=INK_MUTED, dash="dot")))
        fig_dca.update_layout(template=PLOTLY_TEMPLATE, **PLOTLY_LAYOUT_DEFAULTS, height=420,
                               title="Decision Curve — Net Benefit theo ngưỡng nguy cơ",
                               xaxis_title="Ngưỡng nguy cơ (threshold probability)", yaxis_title="Net Benefit")
        st.plotly_chart(fig_dca, width='stretch')
        if dca["useful_threshold_min"] is not None:
            st.success(f"✅ {dca['interpretation']}")
        else:
            st.warning(f"⚠️ {dca['interpretation']}")
        if disease == "hypertension" and dca["useful_threshold_min"] is not None:
            st.markdown(f"""
            <div class='caveat-box'>
            ⚠️ <b>Diễn giải thận trọng:</b> khoảng ngưỡng "hữu ích" hiển thị ở đây ({dca['useful_threshold_min']*100:.0f}-{dca['useful_threshold_max']*100:.0f}%) nhiều khả năng
            là ẢO GIÁC THỐNG KÊ do tỉ lệ dương tính rất cao trong dữ liệu ({dca['prevalence']*100:.1f}%), KHÔNG phải bằng chứng
            mô hình có giá trị lâm sàng thật — DCA so sánh với "Treat All", và khi tỉ lệ mắc bệnh nền đã
            cao sẵn, ngay cả một mô hình không có tín hiệu thật (AUC≈0,50, đã xác nhận ở nhiều mục trước)
            cũng có thể trông "hữu ích" theo phép so sánh này. Không nên dùng kết quả DCA này để kết luận
            mô hình đáng tin cậy — xem lại Label Validity Check và Model Diagnostics ở trên.
            </div>
            """, unsafe_allow_html=True)

    st.markdown("## 9️⃣ So sánh với nghiên cứu đã công bố (Benchmark)")
    bench = adv["benchmark"][disease]
    st.markdown(f"**Kết quả của đề tài:** mô hình **{bench['own_model']}**, ROC-AUC = **{bench['own_auc']:.4f}**")
    bench_rows = [{"Nguồn": "**Đề tài này**", "Mô hình": bench["own_model"], "AUC": bench["own_auc"], "Ghi chú": "Kết quả thực nghiệm của đề tài"}]
    for r in bench["references"]:
        bench_rows.append({"Nguồn": r["nguon"], "Mô hình": r["model"], "AUC": r["auc"], "Ghi chú": r["note"]})
    bench_df = pd.DataFrame(bench_rows)
    fig_bench = px.bar(bench_df, x="AUC", y="Nguồn", orientation="h", template=PLOTLY_TEMPLATE,
                        title="Đối chiếu AUC với các nghiên cứu đã công bố", color="AUC", color_continuous_scale="Tealgrn")
    fig_bench.update_layout(height=320 + 40 * len(bench_rows))
    st.plotly_chart(fig_bench, width='stretch')
    st.dataframe(bench_df, width='stretch')
    if "note_dac_biet" in bench:
        st.markdown(f"<div class='caveat-box'>{bench['note_dac_biet']}</div>", unsafe_allow_html=True)

# ===========================================================================
# 6. DEEP LEARNING / EMBEDDING
# ===========================================================================
    # ------------------------------------------------------------------
    # REVISION V2: Fairness / Robustness / Calibration mở rộng
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 7️⃣ Fairness theo nhóm (mở rộng, revision V2)")
    fx_ = load_experiment_json("fairness_extended", f"{disease}_fairness_extended.json")
    if fx_:
        for attr_ in ("sex", "age_group"):
            a_ = fx_.get(attr_)
            if a_ and "groups" in a_:
                gdf_ = pd.DataFrame(a_["groups"]).T.reset_index().rename(columns={"index": "nhóm"})
                st.markdown(f"**{attr_}** (ngưỡng 0.5 cố định)")
                st.dataframe(gdf_.round(3), hide_index=True, width='stretch')
                if "gaps" in a_:
                    st.caption("DPD={demographic_parity_diff:.3f} · EOD={equal_opportunity_diff:.3f} · FPR diff={fpr_diff:.3f} · PPV diff={ppv_diff:.3f} · Equalized-odds gap={equalized_odds_gap:.3f}".format(**a_["gaps"]))
        st.caption(" ".join(fx_["interpretation_limits"]))
    else:
        st.info("NOT COMPLETED: chưa có fairness_extended.")

    st.markdown("## 8️⃣ Robustness trên TEST độc lập của mô hình đóng băng (revision V2)")
    rb_ = load_experiment_json("robustness_extended", f"{disease}_robustness_extended.json")
    if rb_:
        rn_df = pd.DataFrame(rb_["random_noise"]); ms_df = pd.DataFrame(rb_["missingness_mcar"])
        fig_rb = go.Figure()
        fig_rb.add_trace(go.Scatter(x=rn_df["sigma_x_sd"], y=rn_df["auc_drop"], mode="lines+markers", name="Random noise (σ × SD)"))
        fig_rb.add_trace(go.Scatter(x=ms_df["missing_rate"], y=ms_df["auc_drop"], mode="lines+markers", name="Missingness MCAR (tỉ lệ)"))
        fig_rb.update_layout(template=PLOTLY_TEMPLATE, height=320, title=f"Giảm ROC-AUC so với baseline test = {rb_['baseline_test_auc']:.3f}",
                             xaxis_title="Mức nhiễu / tỉ lệ thiếu", yaxis_title="AUC drop (đơn vị AUC)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_rb, width='stretch')
        ds_ = rb_["distribution_shift"]
        st.caption(f"Mô phỏng dịch chuyển +0.5 SD mọi biến số: AUC {ds_['all_numeric_plus_0.5sd_auc']:.3f}; Brier {ds_['brier_baseline']:.3f} → {ds_['brier_shifted']:.3f}. "
                   + " ".join(rb_["limits"]) + f" Nguồn: robustness_extended ({rb_['timestamp_utc']}).")
    else:
        st.info("NOT COMPLETED: chưa có robustness_extended.")

    st.markdown("## 9️⃣ Calibration mở rộng (revision V2)")
    ce_ = load_experiment_json("calibration_extended", f"{disease}_calibration_extended.json")
    if ce_:
        n_ = ce_["nested_oof"]
        k1_, k2_, k3_, k4_ = st.columns(4)
        k1_.metric("Brier", f"{n_['brier']:.4f}"); k2_.metric("ECE (10 bin)", f"{n_['ece']:.4f}")
        k3_.metric("Calibration slope", f"{n_['calibration_slope']:.3f}"); k4_.metric("Calibration intercept", f"{n_['calibration_intercept']:.3f}")
        rb_df = pd.DataFrame(n_["reliability_bins"])
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=rb_df["mean_pred"], y=rb_df["frac_pos"], mode="lines+markers", name="Mô hình (Nested outer OOF)"))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hiệu chuẩn hoàn hảo", line=dict(dash="dash", color="gray")))
        fig_cal.update_layout(template=PLOTLY_TEMPLATE, height=320, title="Reliability diagram", xaxis_title="Xác suất dự đoán trung bình", yaxis_title="Tỉ lệ dương thực tế",
                              margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_cal, width='stretch')
        f_ = ce_["frozen_model_test"]
        st.caption(f"Hiệu chuẩn lại fit CHỈ trên calibration split, đánh giá trên test độc lập: ECE {f_['uncalibrated']['ece']:.4f} → Platt {f_['platt_fit_on_calibration']['ece']:.4f} / Isotonic {f_['isotonic_fit_on_calibration']['ece']:.4f}. Không áp dụng vào mô hình triển khai.")
    else:
        st.info("NOT COMPLETED: chưa có calibration_extended.")

elif menu == "🧠 Deep Learning & Embedding":
    st.markdown("<h1>🧠 Phân Tích <span class='gradient-text'>Deep Learning (AutoEncoder)</span></h1>", unsafe_allow_html=True)
    st.warning("⚠️ " + EMBEDDING_LIMITS)
    st.markdown("""
    <div class='caveat-box'>
    Kiến trúc: <b>AutoEncoder (Encoder 32 → Bottleneck 8 → Decoder 32)</b>, cài đặt bằng
    <code>MLPRegressor</code> (mạng nơ-ron nhiều lớp học phi tuyến qua backpropagation), embedding
    được trích xuất từ lớp bottleneck. Đây là nhánh Deep Learning trong kiến trúc Hybrid ML+DL —
    chỉ dùng để học biểu diễn phục vụ Similarity Search, KHÔNG thay thế mô hình ML dự đoán rủi ro chính.
    </div>
    """, unsafe_allow_html=True)

    disease = st.selectbox("Chọn bài toán:", _available_embedding_diseases(), format_func=lambda d: DISEASE_LABELS[d], key="dl_disease")
    meta = load_embedding_meta(disease)

    c1, c2, c3 = st.columns(3)
    c1.metric("Số chiều đầu vào", meta["n_input_features"])
    c2.metric("Số chiều Embedding", meta["embedding_dim"])
    c3.metric("MSE tái tạo (Reconstruction)", f"{meta['reconstruction_mse']:.4f}")

    st.markdown("### Loss Curve (quá trình huấn luyện AutoEncoder)")
    loss_df = pd.DataFrame({"epoch": range(1, len(meta["loss_curve"]) + 1), "loss": meta["loss_curve"]})
    fig_loss = px.line(loss_df, x="epoch", y="loss", template=PLOTLY_TEMPLATE, title=f"Reconstruction Loss theo epoch ({meta['n_iterations']} vòng lặp)")
    st.plotly_chart(fig_loss, width='stretch')

    st.markdown("### Không gian Embedding (chiếu từ 8D xuống 2D)")
    viz_method = st.radio("Phương pháp chiếu:", ["PCA", "t-SNE", "UMAP"], horizontal=True, key="embed_viz_method",
                           help="PCA: nhanh, giữ cấu trúc tuyến tính toàn cục. t-SNE/UMAP: phi tuyến, thường tách cụm rõ hơn nhưng khoảng cách giữa các cụm không phản ánh đúng khoảng cách thật.")
    with st.spinner(f"Đang tính {viz_method}..."):
        coords = load_embeddings_2d(disease, method=viz_method)
    fig_emb = px.scatter(coords, x="dim1", y="dim2", color="label", template=PLOTLY_TEMPLATE,
                          title=f"Phân bố bệnh nhân trong không gian Embedding (8D → 2D qua {viz_method})",
                          opacity=0.6, color_discrete_sequence=["#2F9E5B", "#D1483D"])
    st.plotly_chart(fig_emb, width='stretch')
    st.caption("Nếu hai nhóm nhãn tách biệt rõ trong không gian embedding, đây là bằng chứng cho thấy AutoEncoder đã học được biểu diễn có ý nghĩa lâm sàng, hỗ trợ tốt cho việc truy hồi bệnh nhân tương tự. t-SNE/UMAP thường tách cụm rõ hơn PCA vì là phép chiếu phi tuyến, nhưng khoảng cách TUYỆT ĐỐI giữa các điểm/cụm trên 2 phương pháp này không có ý nghĩa định lượng (chỉ nên đọc cấu trúc cụm, không đọc khoảng cách).")

# ===========================================================================
# 7. ABOUT
# ===========================================================================
elif menu == "🎓 Thông Tin Đề Tài":
    st.markdown("<h1>🎓 Đề Tài Nghiên Cứu Khoa Học <span class='gradient-text'>Sinh Viên</span></h1>", unsafe_allow_html=True)
    st.markdown("""
    <div class='glass-card'>
        <h2>📝 Adaptive Explainable Personalized Healthcare Decision Support System<br>using Hybrid Machine Learning and Deep Representation Learning</h2>
        <p><strong>Trường:</strong> Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI)</p>
        <p><strong>Lớp:</strong> DHKL18A3HN</p>
        <p><strong>Hình thức:</strong> Đề tài nghiên cứu khoa học sinh viên (cá nhân)</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔬 Tóm tắt phương pháp luận")
    st.markdown("""
    1. **Adaptive Data Pipeline:** một pipeline dùng chung, điều khiển bằng cấu hình (config-driven), áp dụng cho 3 bài toán mà không cần sửa code lõi.
    2. **Risk Prediction:** so sánh 5 thuật toán (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost) với CV 5-fold.
    3. **Explainable AI:** SHAP (TreeExplainer/LinearExplainer) giải thích cả ở mức toàn cục và từng bệnh nhân.
    4. **Hybrid Deep Learning:** AutoEncoder học biểu diễn bệnh nhân (embedding) phục vụ Similarity Search — kết hợp chứ không thay thế ML.
    5. **Phân tích đồng mắc liên bệnh:** kiểm định thống kê (Chi-square, point-biserial correlation) trên cả đồng mắc thật (nội bộ 1 bộ dữ liệu) và xu hướng liên bệnh (giữa 3 bộ dữ liệu).
    6. **Recommendation Engine:** rule-based có trọng số từ mức độ rủi ro và giá trị lâm sàng từng chỉ số — không thay thế chẩn đoán bác sĩ.
    """)

    st.markdown("### 📚 Tài liệu tham khảo")
    st.markdown("""
    1. Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS.
    2. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* ACM SIGKDD.
    3. Ke, G., et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS.
    4. Prokhorenkova, L., et al. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.
    5. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR.
    6. Nguồn dữ liệu: Kaggle — Hypertension Risk Prediction Dataset; Cardiovascular Disease Dataset; Diabetes Prediction Dataset.
    """)

