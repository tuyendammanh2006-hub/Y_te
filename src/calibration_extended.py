"""
calibration_extended.py — Phase 7 (revision V2)
(1) Nested Outer OOF: Brier, Log Loss, ECE (10 bin), calibration slope/intercept, reliability bins.
(2) Trên mô hình ĐÓNG BĂNG (split): hiệu chuẩn Platt/Isotonic được FIT CHỈ trên tập calibration và ĐÁNH GIÁ trên test độc lập
    (không fit calibration trên test). Không thay đổi mô hình triển khai.
"""
import os, sys, json, time
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
from data_pipeline import fit_transform_to_df, transform_to_df
from eval_metrics import full_metric_set
from advanced_evaluation import official_oof_prob
import split_conformal as sc

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "calibration_extended")


def reliability_bins(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    return [{"bin": b, "n": int((idx == b).sum()), "mean_pred": float(p[idx == b].mean()), "frac_pos": float(y[idx == b].mean())}
            for b in range(n_bins) if (idx == b).any()]


def analyze(disease):
    res = {"disease": disease, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    p, y, _ = official_oof_prob(disease)
    y = np.asarray(y).astype(int)
    res["nested_oof"] = {**full_metric_set(y, p), "mean_predicted_prob": float(p.mean()), "prevalence": float(y.mean()),
                         "reliability_bins": reliability_bins(y, p)}
    # --- hiệu chuẩn lại fit trên calibration, đánh giá trên test ---
    bundle = joblib.load(os.path.join(sc.CONFORMAL_MODEL_DIR, f"{disease}_frozen_model.pkl"))
    meta = json.load(open(os.path.join(sc.CONFORMAL_MODEL_DIR, f"{disease}_calibration.json"), encoding="utf-8"))
    X, yy, _ = sc._load(disease, "full")
    _, cal, te = sc.three_way_split(yy, meta["split_seed"])
    pc = bundle["model"].predict_proba(transform_to_df(bundle["preprocessor"], X.iloc[cal]))[:, 1]
    pt = bundle["model"].predict_proba(transform_to_df(bundle["preprocessor"], X.iloc[te]))[:, 1]
    logit = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pc), yy[cal])
    iso = IsotonicRegression(out_of_bounds="clip").fit(pc, yy[cal])
    res["frozen_model_test"] = {
        "algorithm": bundle["algorithm"], "n_calibration": int(len(cal)), "n_test": int(len(te)),
        "uncalibrated": full_metric_set(yy[te], pt),
        "platt_fit_on_calibration": full_metric_set(yy[te], platt.predict_proba(logit(pt))[:, 1]),
        "isotonic_fit_on_calibration": full_metric_set(yy[te], np.clip(iso.predict(pt), 0, 1)),
        "note": "Hiệu chuẩn chỉ fit trên calibration split; test không tham gia. Không áp dụng vào mô hình triển khai."}
    return res


def run_all(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    for d in ["hypertension_nhanes", "cardio", "diabetes", "hypertension"]:
        log(f"[calibration] {d}")
        with open(os.path.join(out_dir, f"{d}_calibration_extended.json"), "w", encoding="utf-8") as f:
            json.dump(analyze(d), f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    run_all(log=lambda m: print(m, flush=True))
