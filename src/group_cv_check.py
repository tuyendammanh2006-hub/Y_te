"""
group_cv_check.py
=================
Kiểm chứng tác động của trùng lặp vector đặc trưng (Cardio ~2.3% hàng test, Diabetes ~0.2%):
so sánh StratifiedKFold(5) thông thường với StratifiedGroupKFold(5) gộp nhóm theo hash vector đặc trưng.

Mục tiêu:
  - Đảm bảo 0% trùng vector đặc trưng giữa train và test trong Group CV.
  - Đo chênh lệch ROC-AUC (StratifiedGroupKFold vs StratifiedKFold) với cùng mô hình và preprocessor fit trong fold.

Chạy: python src/group_cv_check.py
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORTS_DIR
from data_pipeline import load_raw, clean, get_feature_frame, get_label, get_screening_features, build_preprocessor
from leakage_audit import _keys

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "group_cv")


def compare_cv_vs_group_cv(disease, track="full", model_name="CatBoost", n_splits=5, seed=42):
    from train_models import make_model

    df = clean(disease, load_raw(disease)).reset_index(drop=True)
    if track == "screening":
        sc = get_screening_features(disease)
        if sc is None:
            raise ValueError(f"{disease}: không có Track A")
        num, cat = sc
        X = get_feature_frame(disease, df, num, cat).reset_index(drop=True)
        build = lambda: build_preprocessor(disease, num, cat)
    else:
        X = get_feature_frame(disease, df).reset_index(drop=True)
        build = lambda: build_preprocessor(disease)
    y = get_label(disease, df).values.astype(int)
    groups = _keys(X)
    n_unique_groups = int(len(np.unique(groups)))

    def _run_splitter(splitter, use_groups=False):
        oof = np.zeros(len(y))
        fold_aucs = []
        overlap_counts = []
        splits = splitter.split(X, y, groups) if use_groups else splitter.split(X, y)
        for tr, te in splits:
            overlap_counts.append(int(np.isin(groups[te], groups[tr]).sum()))
            pp = build()
            A = pp.fit_transform(X.iloc[tr])
            B = pp.transform(X.iloc[te])
            A = A.toarray() if hasattr(A, "toarray") else A
            B = B.toarray() if hasattr(B, "toarray") else B
            mdl = make_model(model_name).fit(A, y[tr])
            p = mdl.predict_proba(B)[:, 1]
            oof[te] = p
            fold_aucs.append(float(roc_auc_score(y[te], p)))
        return {
            "fold_auc_mean": float(np.mean(fold_aucs)),
            "fold_auc_sd": float(np.std(fold_aucs, ddof=1)),
            "oof_auc": float(roc_auc_score(y, oof)),
            "oof_ap": float(average_precision_score(y, oof)),
            "oof_brier": float(brier_score_loss(y, oof)),
            "mean_test_feature_overlap_rows": float(np.mean(overlap_counts)),
            "max_test_feature_overlap_rows": int(np.max(overlap_counts)),
        }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    res_std = _run_splitter(skf, use_groups=False)
    res_grp = _run_splitter(sgkf, use_groups=True)

    return {
        "disease": disease,
        "track": track,
        "model": model_name,
        "n_rows": int(len(y)),
        "n_unique_feature_groups": n_unique_groups,
        "duplicate_feature_rows": int(len(y) - n_unique_groups),
        "duplicate_feature_frac": float((len(y) - n_unique_groups) / len(y)),
        "stratified_kfold": res_std,
        "stratified_group_kfold": res_grp,
        "delta_oof_auc_group_minus_std": float(res_grp["oof_auc"] - res_std["oof_auc"]),
        "delta_fold_auc_group_minus_std": float(res_grp["fold_auc_mean"] - res_std["fold_auc_mean"]),
    }


def run(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    jobs = [
        ("cardio", "full", "CatBoost"),
        ("cardio", "screening", "CatBoost"),
        ("diabetes", "full", "CatBoost"),
        ("diabetes", "screening", "LogisticRegression"),
    ]
    results = []
    for d, t, m in jobs:
        log(f"[group_cv] {d}/{t} ({m})")
        r = compare_cv_vs_group_cv(d, t, m)
        log(f"  std AUC={r['stratified_kfold']['oof_auc']:.4f} (overlap={r['stratified_kfold']['max_test_feature_overlap_rows']}) "
            f"| group AUC={r['stratified_group_kfold']['oof_auc']:.4f} (overlap={r['stratified_group_kfold']['max_test_feature_overlap_rows']}) "
            f"| delta={r['delta_oof_auc_group_minus_std']:+.4f}")
        results.append(r)
    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "StratifiedKFold vs StratifiedGroupKFold (grouped by exact/rounded feature vector hash)",
        "results": results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return payload


if __name__ == "__main__":
    run(log=lambda m: print(m, flush=True))
