"""
leakage_audit.py — Phase 6/10 (revision V2): kiểm tra leakage thực nghiệm giữa các giai đoạn chia dữ liệu.
  * Không trùng hàng đầy đủ (đặc trưng+nhãn) sau clean().
  * Trùng VECTOR ĐẶC TRƯNG (nhãn có thể khác) giữa train và test của outer-fold đầu tiên và giữa train/calibration/test của split conformal:
    tỉ lệ hàng test có bản sao đặc trưng trong train; tỉ lệ có nhãn mâu thuẫn.
  * Các tập chia rời nhau, đủ phủ, và tái lập theo seed.
Kết quả ghi vào reports/experiments/leakage_audit/summary.json.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORTS_DIR
from data_pipeline import load_raw, clean, get_feature_frame, get_label
import split_conformal as sc

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "leakage_audit")


def _keys(X):
    return pd.util.hash_pandas_object(X.round(6).astype(str), index=False).values


def dup_stats(Xtr, ytr, Xte, yte):
    ktr, kte = _keys(Xtr), _keys(Xte)
    lab = pd.Series(ytr).groupby(ktr).agg(["min", "max"])
    in_train = np.isin(kte, ktr)
    conflict = 0
    if in_train.any():
        m = pd.Series(yte[in_train]).values
        sub = lab.reindex(kte[in_train])
        conflict = int(((sub["min"].values != m) | (sub["max"].values != m)).sum())
    return {"n_test": int(len(kte)), "test_rows_with_feature_duplicate_in_train": int(in_train.sum()),
            "frac": float(in_train.mean()), "of_which_label_conflicts_or_differs": conflict}


def audit(disease, seed=42):
    df = clean(disease, load_raw(disease)).reset_index(drop=True)
    X, y = get_feature_frame(disease, df).reset_index(drop=True), get_label(disease, df).values.astype(int)
    full = pd.concat([X, pd.Series(y, name="_y")], axis=1)
    res = {"disease": disease, "n": int(len(X)), "full_row_duplicates_after_clean": int(full.duplicated().sum()),
           "feature_vector_duplicates_after_clean": int(X.duplicated().sum()),
           "labels_binary": sorted(set(np.unique(y).tolist())) == [0, 1]}
    tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)))
    res["outer_fold1"] = {**dup_stats(X.iloc[tr], y[tr], X.iloc[te], y[te]),
                          "disjoint": not (set(tr) & set(te))}
    a, b, c = sc.three_way_split(y, sc.SPLIT_SEED)
    res["conformal_split"] = {
        "disjoint": not (set(a) & set(b)) and not (set(a) & set(c)) and not (set(b) & set(c)),
        "complete": len(a) + len(b) + len(c) == len(y),
        "calibration_vs_train": dup_stats(X.iloc[a], y[a], X.iloc[b], y[b]),
        "test_vs_train": dup_stats(X.iloc[a], y[a], X.iloc[c], y[c]),
        "test_vs_calibration": dup_stats(X.iloc[b], y[b], X.iloc[c], y[c])}
    return res


def run(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    out = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}
    for d in ["hypertension_nhanes", "cardio", "diabetes", "hypertension"]:
        log(f"[leakage] {d}")
        out["datasets"][d] = audit(d)
    out["interpretation"] = ("Trùng vector đặc trưng giữa train và test (đặc biệt với đặc trưng rời rạc như Cardio/Diabetes) làm hiệu năng "
                             "có thể lạc quan hơn so với bệnh nhân hoàn toàn mới; đây KHÔNG phải leakage tiền xử lý và không bị loại vì đó là "
                             "các hồ sơ khác nhau có cùng đặc trưng. Nếu muốn ước lượng chặt chẽ, nên gộp nhóm theo vector đặc trưng khi chia (Group CV).")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    return out


if __name__ == "__main__":
    run(log=lambda m: print(m, flush=True))
