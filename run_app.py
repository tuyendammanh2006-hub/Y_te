"""
run_app.py
==========
Script tiện ích:
  1) Nếu chưa có model/embedding đã huấn luyện -> tự động chạy pipeline huấn luyện.
  2) Khởi chạy Streamlit dashboard.

Sử dụng:
    python run_app.py            # tự kiểm tra & train nếu thiếu, rồi mở app
    python run_app.py --train    # ép huấn luyện lại từ đầu (ghi đè model cũ)
"""
import os
import sys
import subprocess
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
APP_PATH = os.path.join(BASE_DIR, "app", "main.py")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def needs_training():
    required = [
        "hypertension_best_model.pkl", "cardio_best_model.pkl", "diabetes_best_model.pkl",
    ]
    return any(not os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)


def needs_embedding():
    emb_dir = os.path.join(MODELS_DIR, "embeddings")
    required = [
        "hypertension_autoencoder.pkl", "cardio_autoencoder.pkl", "diabetes_autoencoder.pkl",
    ]
    return any(not os.path.exists(os.path.join(emb_dir, f)) for f in required)


def run_pipeline_step(script_name):
    print(f"--> Đang chạy {script_name} ...")
    subprocess.run([sys.executable, os.path.join(SRC_DIR, script_name)], check=True, cwd=SRC_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Ép huấn luyện lại toàn bộ pipeline")
    args = parser.parse_args()

    if args.train or not os.path.exists(os.path.join(BASE_DIR, "reports", "data_quality_report.json")):
        run_pipeline_step("data_quality.py")
    if args.train or needs_training():
        run_pipeline_step("train_models.py")
    if args.train or needs_embedding():
        run_pipeline_step("embedding.py")
    if args.train or not os.path.exists(os.path.join(BASE_DIR, "reports", "comorbidity_within_dataset.json")):
        run_pipeline_step("comorbidity.py")
    if args.train or not os.path.exists(os.path.join(BASE_DIR, "reports", "advanced_evaluation.json")):
        run_pipeline_step("advanced_evaluation.py")
    if args.train or not os.path.exists(os.path.join(MODELS_DIR, "cardio_screening_best_model.pkl")):
        run_pipeline_step("train_screening_models.py")
    if args.train or not os.path.exists(os.path.join(BASE_DIR, "reports", "model_diagnostics.json")):
        run_pipeline_step("model_diagnostics.py")
    if args.train or not os.path.exists(os.path.join(BASE_DIR, "reports", "model_cards", "cardio_model_card.json")):
        run_pipeline_step("model_card.py")

    print("--> Khởi chạy Streamlit dashboard tại http://localhost:8501 ...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", APP_PATH])


if __name__ == "__main__":
    main()
