"""
label_noise_experiment.py
=========================
CONTROLLED LABEL NOISE EXPERIMENT (revision V2, Phase 8.3 + Phase 5 inputs).

Câu hỏi (RQ1/RQ2/RQ3): Label Validity Assessment có phát hiện được suy giảm chất lượng nhãn khi ta
chủ động làm nhiễu nhãn một bộ dữ liệu có nhãn "gần sạch" hay không?

Nguyên tắc:
  * Dữ liệu gốc KHÔNG bị sửa: mọi nhiễu áp lên bản sao của vector nhãn.
  * Có ground truth rõ ràng: `clean_label` (nhãn gốc), `noisy_label` (sau nhiễu), `flipped` (mặt nạ nhiễu).
    Lưu ý: "clean" nghĩa là nhãn gốc của dataset, KHÔNG chứng minh dataset gốc không có nhiễu sẵn.
    NHANES có nhãn suy trực tiếp từ BP đo được (quy tắc ACC/AHA 2017) nên là trường hợp sạch nhất.
  * Ngưỡng của detector là các hằng số khai báo sẵn trong data_quality.THRESHOLDS (KHÔNG tinh chỉnh trên
    kết quả của thí nghiệm này, không dùng tập test). Detector instance-level dùng ngưỡng theo lớp suy từ
    chính phân phối self-confidence (kiểu confident learning), không dùng ground truth.
  * Đánh giá detector (dataset-level, instance-level) TÁCH BIỆT với hiệu năng mô hình dự đoán bệnh
    (model_impact.csv: huấn luyện trên nhãn nhiễu, đánh giá trên nhãn sạch).

Bốn dạng nhiễu (ρ = tham số danh nghĩa; realized_rate luôn được ghi lại):
  symmetric          : mỗi mẫu đổi nhãn độc lập với xác suất ρ.
  class_dependent    : P(1→0)=ρ, P(0→1)=ρ/4 (bất đối xứng).
  feature_dependent  : xác suất đổi ∝ độ gần ranh giới quyết định (instance-dependent), trung bình ≈ ρ,
                       trần 0.9; ranh giới lấy từ LR OOF trên nhãn gốc, cố định theo dataset.
  random_flip        : chọn ĐÚNG round(ρ·n) mẫu ngẫu nhiên không hoàn lại rồi đổi nhãn.
Mức ρ: 0, 5, 10, 20, 30, 40 %.
"""
import os
import sys
import json
import time
import zlib
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
from data_pipeline import load_raw, clean, get_feature_frame, build_preprocessor
import data_quality as dq

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "label_noise_experiment")
NOISE_TYPES = ["symmetric", "class_dependent", "feature_dependent", "random_flip"]
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
DATASETS = ["hypertension_nhanes", "cardio", "diabetes"]
N_SEEDS_DETECTOR = 10
N_SEEDS_HEALTH = 3
N_SEEDS_MODEL = 3
BASE_SEED = 20261120


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


# ---------------------------------------------------------------------------
# Sinh nhiễu (thuần hàm, kiểm thử được)
# ---------------------------------------------------------------------------
def boundary_weights(X_numeric, y, seed=0):
    """w_i = 1 - |2p_i - 1| từ LR OOF trên NHÃN GỐC (cố định theo dataset)."""
    Z = (X_numeric - X_numeric.mean(0)) / (X_numeric.std(0) + 1e-9)
    p = cross_val_predict(LogisticRegression(max_iter=500), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return 1.0 - np.abs(2 * p - 1)


def inject_noise(y, noise_type, rho, rng, boundary_w=None):
    """Trả (y_noisy, flipped_mask). Không sửa y đầu vào."""
    y = np.asarray(y).astype(int).copy()
    n = len(y)
    if not (0.0 <= rho < 0.5):
        raise ValueError("rho phải thuộc [0, 0.5)")
    if noise_type == "symmetric":
        flip = rng.rand(n) < rho
    elif noise_type == "class_dependent":
        flip = np.where(y == 1, rng.rand(n) < rho, rng.rand(n) < rho / 4.0)
    elif noise_type == "feature_dependent":
        if boundary_w is None:
            raise ValueError("feature_dependent cần boundary_w")
        w = np.asarray(boundary_w, dtype=float)
        prob = np.clip(rho * w / max(w.mean(), 1e-9), 0.0, 0.9)
        flip = rng.rand(n) < prob
    elif noise_type == "random_flip":
        k = int(round(rho * n))
        flip = np.zeros(n, dtype=bool)
        if k > 0:
            flip[rng.choice(n, size=k, replace=False)] = True
    else:
        raise ValueError(f"noise_type không hợp lệ: {noise_type}")
    y_noisy = y.copy()
    y_noisy[flip] = 1 - y_noisy[flip]
    return y_noisy, flip


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
def dataset_level_detector(df, y_noisy, cfg):
    """Label Validity Assessment hiện có (ngưỡng cố định). flagged = status != PASS."""
    d2 = df.copy()
    d2["_label"] = y_noisy
    res = dq.check_label_validity(d2, cfg)
    aucs = [r["auc"] for r in res["raw_results"]]
    return {
        "status": res["status"],
        "flagged": res["status"] != dq.PASS,
        "suspicion_score": float(1.0 - np.mean(aucs)) if aucs else float("nan"),  # AUC thấp ⇒ nghi ngờ cao
        "mean_defining_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "min_defining_auc": float(np.min(aucs)) if aucs else float("nan"),
        "max_abs_cohens_d": float(np.max(np.abs([r["cohens_d"] for r in res["raw_results"]]))) if aucs else float("nan"),
        "n_defining_significant": int(sum(r["significant"] for r in res["raw_results"])),
        "n_defining": len(res["raw_results"]),
    }, res


def _oof_probs_defining(Zdef, y_noisy, seed):
    """Tính xác suất OOF 5-fold Stratified LR trên các biến định nghĩa (dùng chung cho 2 detector)."""
    Z = (Zdef - Zdef.mean(0)) / (Zdef.std(0) + 1e-9)
    return cross_val_predict(
        LogisticRegression(max_iter=500),
        Z,
        y_noisy,
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        method="predict_proba",
    )


def instance_level_detector(Zdef, y_noisy, seed, pred_probs=None):
    """Confident-learning-style: LR OOF trên biến định nghĩa; flagged nếu self-confidence < trung bình
    self-confidence của lớp nhãn quan sát. score = 1 - self_confidence (dùng cho ROC-AUC)."""
    if pred_probs is None:
        pred_probs = _oof_probs_defining(Zdef, y_noisy, seed)
    p1 = pred_probs[:, 1]
    self_conf = np.where(y_noisy == 1, p1, 1 - p1)
    thr = {c: self_conf[y_noisy == c].mean() for c in (0, 1)}
    flagged = self_conf < np.where(y_noisy == 1, thr[1], thr[0])
    return flagged, 1.0 - self_conf


def cleanlab_detector(Zdef, y_noisy, seed, pred_probs=None):
    """Baseline Confident Learning chuẩn (cleanlab: find_label_issues + get_label_quality_scores)
    trên cùng Zdef, cùng LR OOF pred_probs để so sánh công bằng với instance_level_detector."""
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    if pred_probs is None:
        pred_probs = _oof_probs_defining(Zdef, y_noisy, seed)
    flagged = find_label_issues(labels=y_noisy, pred_probs=pred_probs, return_indices_ranked_by=None)
    quality = get_label_quality_scores(labels=y_noisy, pred_probs=pred_probs)
    return np.asarray(flagged, dtype=bool), 1.0 - np.asarray(quality, dtype=float)


def confusion_metrics(flipped, flagged, score=None):
    flipped, flagged = np.asarray(flipped, bool), np.asarray(flagged, bool)
    tp = int((flipped & flagged).sum()); fp = int((~flipped & flagged).sum())
    tn = int((~flipped & ~flagged).sum()); fn = int((flipped & ~flagged).sum())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp + fp) and (tp + fn) and (prec + rec) > 0 else float("nan")
    auc = float("nan")
    if score is not None and flipped.any() and (~flipped).any():
        auc = float(roc_auc_score(flipped, score))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": prec, "recall": rec, "specificity": spec,
            "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
            "fnr": fn / (fn + tp) if (fn + tp) else float("nan"), "f1": f1, "roc_auc": auc,
            "flag_rate": float(flagged.mean())}


# ---------------------------------------------------------------------------
def _prepare(disease):
    cfg = DISEASE_CONFIGS[disease]
    df = clean(disease, load_raw(disease))
    y = df["_label"].values.astype(int)
    defining = [c for c in cfg.get("defining_features", []) if c in df.columns]
    Zdef = df[defining].astype(float).fillna(df[defining].median()).values
    Xnum = get_feature_frame(disease, df)[[c for c in cfg["numeric_features"]]].astype(float)
    Xnum = Xnum.fillna(Xnum.median()).values
    bw = boundary_weights(Xnum, y, seed=_seed(disease, "boundary"))
    return cfg, df, y, defining, Zdef, bw


def run_experiment(datasets=None, levels=None, noise_types=None, n_seeds=N_SEEDS_DETECTOR,
                   n_seeds_health=N_SEEDS_HEALTH, n_seeds_model=N_SEEDS_MODEL, out_dir=None,
                   with_model=True, log=print):
    datasets = datasets or DATASETS
    levels = levels or LEVELS
    noise_types = noise_types or NOISE_TYPES
    out_dir = out_dir or OUT_DIR
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    config = {"datasets": datasets, "levels": levels, "noise_types": noise_types, "n_seeds_detector": n_seeds,
              "n_seeds_health_score": n_seeds_health, "n_seeds_model_impact": n_seeds_model, "base_seed": BASE_SEED,
              "thresholds_used": dq.THRESHOLDS, "health_score_weights": dq.HEALTH_SCORE_WEIGHTS,
              "class_dependent_definition": "P(1->0)=rho, P(0->1)=rho/4",
              "feature_dependent_definition": "flip prob ∝ closeness to decision boundary (clean-label LR OOF), mean≈rho, cap 0.9",
              "detectors": {"dataset_level": "Label Validity Assessment (data_quality.check_label_validity), flagged if status != PASS",
                            "instance_level": "confident-learning-style OOF LR on defining features, class-wise mean self-confidence threshold",
                            "cleanlab_baseline": "cleanlab.filter.find_label_issues + cleanlab.rank.get_label_quality_scores (same OOF LR pred_probs on defining features)"},
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "configuration.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)

    rows, model_rows = [], []
    part_dir = os.path.join(out_dir, "partial")
    os.makedirs(part_dir, exist_ok=True)
    for disease in datasets:
        pr, pm = os.path.join(part_dir, f"{disease}_results.csv"), os.path.join(part_dir, f"{disease}_model_impact.csv")
        if os.path.exists(pr) and (not with_model or os.path.exists(pm)):  # CHECKPOINT: dataset đã xong ⇒ nạp lại
            rows += pd.read_csv(pr).to_dict("records")
            if with_model:
                model_rows += pd.read_csv(pm).to_dict("records")
            log(f"[{disease}] đã có checkpoint, bỏ qua")
            continue
        n_rows0, n_model0 = len(rows), len(model_rows)
        t0 = time.time()
        cfg, df, y, defining, Zdef, bw = _prepare(disease)
        X_raw = get_feature_frame(disease, df)
        orig_hash = pd.util.hash_pandas_object(df["_label"]).sum()
        log(f"[{disease}] n={len(y)} defining={defining}")
        for ntype in noise_types:
            for rho in levels:
                for s in range(n_seeds):
                    rng = np.random.RandomState(_seed(BASE_SEED, disease, ntype, rho, s))
                    y_noisy, flipped = inject_noise(y, ntype, rho, rng, bw)
                    ds, vres = dataset_level_detector(df, y_noisy, cfg)
                    pred_probs = _oof_probs_defining(Zdef, y_noisy, seed=s)
                    flagged, score = instance_level_detector(Zdef, y_noisy, seed=s, pred_probs=pred_probs)
                    inst = confusion_metrics(flipped, flagged, score)
                    cl_flagged, cl_score = cleanlab_detector(Zdef, y_noisy, seed=s, pred_probs=pred_probs)
                    cl = confusion_metrics(flipped, cl_flagged, cl_score)
                    row = {"dataset": disease, "noise_type": ntype, "noise_level": rho, "seed": s,
                           "realized_noise_rate": float(flipped.mean()), "n": len(y),
                           "positive_rate_noisy": float(y_noisy.mean()),
                           **{f"ds_{k}": v for k, v in ds.items()},
                           **{f"inst_{k}": v for k, v in inst.items()},
                           **{f"cl_{k}": v for k, v in cl.items()}}
                    if s < n_seeds_health:
                        d2 = df.copy(); d2["_label"] = y_noisy
                        chk = {
                            "Class Balance": dq.check_class_balance(pd.Series(y_noisy)),
                            "Univariate Leakage Risk Screening": dq.check_leakage_risk(X_raw, pd.Series(y_noisy), cfg),
                            "Label Validity": vres,
                            "Feature Importance Consistency": dq.check_feature_importance_consistency(disease, d2, cfg),
                        }
                        for name, c in chk.items():
                            key = name.lower().replace(" ", "_")
                            row[f"chk_{key}_status"] = c["status"]
                            row[f"chk_{key}_metric"] = c.get("metric_value", np.nan)
                    rows.append(row)
                if with_model:
                    model_rows += _model_impact(disease, df, y, ntype, rho, bw, n_seeds_model)
            log(f"  [{disease}/{ntype}] xong ({time.time() - t0:.0f}s)")
        assert pd.util.hash_pandas_object(df["_label"]).sum() == orig_hash, "Nhãn gốc bị sửa!"
        pd.DataFrame(rows[n_rows0:]).to_csv(pr + ".tmp", index=False); os.replace(pr + ".tmp", pr)
        if with_model:
            pd.DataFrame(model_rows[n_model0:]).to_csv(pm + ".tmp", index=False); os.replace(pm + ".tmp", pm)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    model_df = pd.DataFrame(model_rows) if model_rows else None
    if model_df is None:
        existing_mp = os.path.join(out_dir, "model_impact.csv")
        if os.path.exists(existing_mp):
            model_df = pd.read_csv(existing_mp)
    elif len(model_rows):
        model_df.to_csv(os.path.join(out_dir, "model_impact.csv"), index=False)
    summary = summarize(res, model_df)
    summary["configuration"] = config
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    try:
        make_plots(res, pd.DataFrame(model_rows) if model_rows else None, os.path.join(out_dir, "plots"))
    except Exception as e:  # vẽ hình lỗi không làm mất kết quả
        log(f"  (cảnh báo) lỗi vẽ hình: {e!r}")
    return summary


def _model_impact(disease, df, y, ntype, rho, bw, n_seeds):
    """Hiệu năng mô hình dự đoán khi huấn luyện trên nhãn nhiễu: đánh giá cả trên nhãn SẠCH và nhãn nhiễu.
    Tách biệt với đánh giá detector. LightGBM, 3-fold, tiền xử lý fit trong fold."""
    from lightgbm import LGBMClassifier
    X = get_feature_frame(disease, df).reset_index(drop=True)
    out = []
    for s in range(n_seeds):
        rng = np.random.RandomState(_seed(BASE_SEED, "model", disease, ntype, rho, s))
        yn, fl = inject_noise(y, ntype, rho, rng, bw)
        skf = StratifiedKFold(3, shuffle=True, random_state=s)
        pc, pn = np.zeros(len(y)), np.zeros(len(y))
        pred = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            pp = build_preprocessor(disease)
            A = pp.fit_transform(X.iloc[tr]); B = pp.transform(X.iloc[te])
            A = A.toarray() if hasattr(A, "toarray") else A
            B = B.toarray() if hasattr(B, "toarray") else B
            m = LGBMClassifier(n_estimators=150, learning_rate=0.08, n_jobs=1, random_state=s, verbose=-1).fit(A, yn[tr])
            pred[te] = m.predict_proba(B)[:, 1]
        out.append({"dataset": disease, "noise_type": ntype, "noise_level": rho, "seed": s,
                    "realized_noise_rate": float(fl.mean()),
                    "auc_eval_on_clean_labels": float(roc_auc_score(y, pred)),
                    "auc_eval_on_noisy_labels": float(roc_auc_score(yn, pred))})
    return out


def summarize(res, model_df=None):
    out = {"dataset_level_detection": [], "instance_level_detection": [], "cleanlab_detection": [],
           "detector_comparison": [], "health_inputs": [], "model_impact": []}
    has_cl = "cl_precision" in res.columns
    for (d, t), g in res.groupby(["dataset", "noise_type"]):
        clean_g = g[g["noise_level"] == 0.0]
        for rho, gg in g.groupby("noise_level"):
            rec = {"dataset": d, "noise_type": t, "noise_level": rho, "n_seeds": int(len(gg)),
                   "realized_noise_rate_mean": float(gg["realized_noise_rate"].mean()),
                   "ds_flag_rate": float(gg["ds_flagged"].mean()),   # rho=0: false alarm; rho>0: detection rate
                   "ds_status_counts": gg["ds_status"].value_counts().to_dict(),
                   "ds_mean_defining_auc": float(gg["ds_mean_defining_auc"].mean()),
                   "ds_max_abs_cohens_d": float(gg["ds_max_abs_cohens_d"].mean())}
            if rho > 0 and len(clean_g):
                lab = np.r_[np.zeros(len(clean_g)), np.ones(len(gg))]
                sc = np.r_[clean_g["ds_suspicion_score"].values, gg["ds_suspicion_score"].values]
                fl = np.r_[clean_g["ds_flagged"].values, gg["ds_flagged"].values].astype(bool)
                rec["ds_roc_auc_vs_clean_runs"] = float(roc_auc_score(lab, sc))
                rec["ds_precision"] = float(((fl) & (lab == 1)).sum() / max(fl.sum(), 1)) if fl.any() else None
                rec["ds_recall_detection_rate"] = float(fl[lab == 1].mean())
                rec["ds_specificity"] = float((~fl[lab == 0]).mean())
                rec["ds_fpr"] = float(fl[lab == 0].mean())
                rec["ds_fnr"] = float((~fl[lab == 1]).mean())
                p, r_ = rec["ds_precision"], rec["ds_recall_detection_rate"]
                rec["ds_f1"] = float(2 * p * r_ / (p + r_)) if p and r_ else None
            out["dataset_level_detection"].append(rec)
            inst = {"dataset": d, "noise_type": t, "noise_level": rho}
            for m in ["precision", "recall", "specificity", "fpr", "fnr", "f1", "roc_auc", "flag_rate"]:
                v = gg[f"inst_{m}"].astype(float)
                inst[m + "_mean"] = None if v.isna().all() else float(v.mean())
                inst[m + "_sd"] = None if v.isna().all() or len(v) < 2 else float(v.std(ddof=1))
            out["instance_level_detection"].append(inst)
            if has_cl:
                cl_rec = {"dataset": d, "noise_type": t, "noise_level": rho}
                for m in ["precision", "recall", "specificity", "fpr", "fnr", "f1", "roc_auc", "flag_rate"]:
                    v = gg[f"cl_{m}"].astype(float)
                    cl_rec[m + "_mean"] = None if v.isna().all() else float(v.mean())
                    cl_rec[m + "_sd"] = None if v.isna().all() or len(v) < 2 else float(v.std(ddof=1))
                out["cleanlab_detection"].append(cl_rec)
                comp = {"dataset": d, "noise_type": t, "noise_level": rho}
                for m in ["precision", "recall", "fpr", "f1", "roc_auc"]:
                    vi, vc = inst.get(f"{m}_mean"), cl_rec.get(f"{m}_mean")
                    comp[f"inst_{m}"] = vi
                    comp[f"cleanlab_{m}"] = vc
                    comp[f"diff_cleanlab_minus_inst_{m}"] = (None if (vi is None or vc is None) else float(vc - vi))
                out["detector_comparison"].append(comp)
    if model_df is not None and len(model_df):
        for (d, t, rho), g in model_df.groupby(["dataset", "noise_type", "noise_level"]):
            out["model_impact"].append({"dataset": d, "noise_type": t, "noise_level": rho, "n_seeds": int(len(g)),
                                        "auc_clean_eval_mean": float(g["auc_eval_on_clean_labels"].mean()),
                                        "auc_clean_eval_sd": float(g["auc_eval_on_clean_labels"].std(ddof=1)) if len(g) > 1 else None,
                                        "auc_noisy_eval_mean": float(g["auc_eval_on_noisy_labels"].mean())})
    out["notes"] = [
        "ds_flag_rate ở noise_level=0 là TỈ LỆ BÁO ĐỘNG GIẢ trên dữ liệu gốc (không phải 'detection').",
        "Kết quả được báo cáo nguyên trạng, kể cả khi detector không phát hiện được một dạng/mức nhiễu.",
        "'Clean' = nhãn gốc của dataset, không đảm bảo dataset gốc hoàn toàn không có nhiễu.",
    ]
    return out


def make_plots(res, model_df, plot_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for d, g in res.groupby("dataset"):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for t, gt in g.groupby("noise_type"):
            a = gt.groupby("noise_level")
            ax[0].plot(a["ds_flagged"].mean().index * 100, a["ds_flagged"].mean().values, marker="o", label=t)
            ax[1].plot(a["ds_mean_defining_auc"].mean().index * 100, a["ds_mean_defining_auc"].mean().values, marker="o", label=t)
            ax[2].plot(a["inst_recall"].mean().index * 100, a["inst_recall"].mean().values, marker="o", label=t)
        ax[0].set_title(f"{d}: dataset-level flag rate\n(ρ=0 ⇒ false alarm rate)"); ax[0].set_ylabel("Tỉ lệ bị gắn cờ (qua seeds)")
        ax[1].set_title("Mean AUC đơn biến của biến định nghĩa"); ax[1].axhline(0.6, ls="--", c="gray")
        ax[1].set_ylabel("AUC (thấp ⇒ nhãn kém nhất quán)")
        ax[2].set_title("Instance-level recall (nhãn nhiễu bị gắn cờ)"); ax[2].set_ylabel("Recall")
        for a_ in ax: a_.set_xlabel("Mức nhiễu danh nghĩa ρ (%)"); a_.legend(fontsize=7); a_.set_ylim(-0.02, 1.02) if a_ is not ax[1] else None
        fig.suptitle(f"Controlled label noise — {d} (nguồn: results.csv, {res[res.dataset==d]['seed'].nunique()} seeds)", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, f"detection_{d}.png"), dpi=110); plt.close(fig)
    if model_df is not None and len(model_df):
        fig, axs = plt.subplots(1, model_df["dataset"].nunique(), figsize=(5 * model_df["dataset"].nunique(), 4), squeeze=False)
        for ax, (d, g) in zip(axs[0], model_df.groupby("dataset")):
            for t, gt in g.groupby("noise_type"):
                m = gt.groupby("noise_level")["auc_eval_on_clean_labels"].mean()
                ax.plot(m.index * 100, m.values, marker="o", label=t)
            ax.set_title(f"{d}: AUC (huấn luyện nhãn nhiễu → đánh giá nhãn sạch)", fontsize=8)
            ax.set_xlabel("Mức nhiễu danh nghĩa ρ (%)"); ax.set_ylabel("ROC-AUC (3-fold, LightGBM)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "model_impact.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=N_SEEDS_DETECTOR)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args()
    run_experiment(datasets=a.datasets, n_seeds=a.seeds, out_dir=a.out, with_model=not a.no_model,
                   log=lambda m: print(m, flush=True))
