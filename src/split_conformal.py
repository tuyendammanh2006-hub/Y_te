"""
split_conformal.py
==================
SPLIT CONFORMAL PREDICTION đúng quy trình (revision V2, Phase 2).

    Train (fit preprocessor + chọn thuật toán + fit model)
        -> Calibration (chỉ tính q_hat, mô hình đã đóng băng)
        -> Independent Test (chỉ đánh giá coverage, không tham gia chọn q_hat)

Nonconformity score: s(x, y) = 1 - p_hat(y | x). Tập dự đoán: {c : 1 - p_hat(c|x) <= q_hat}.
q_hat = quantile hữu hạn mẫu: phần tử thứ ceil((n+1)(1-alpha)) trong các score hiệu chỉnh đã sắp xếp
(= +inf nếu ceil((n+1)(1-alpha)) > n, nghĩa là tập luôn chứa cả hai nhãn).

Đảm bảo lý thuyết (marginal coverage >= 1-alpha) chỉ đúng với dữ liệu mới EXCHANGEABLE với tập
calibration. Chia ngẫu nhiên trong cùng một bộ dữ liệu làm giả định đó đúng "theo thiết kế" trong bộ
dữ liệu này; nó KHÔNG chứng minh cho bệnh nhân từ quần thể/bệnh viện khác. Coverage theo lớp
(class-conditional) KHÔNG được đảm bảo và được báo cáo riêng.

Ba loại kết quả được tách biệt: singleton (1 nhãn), uncertain ({0,1}), empty ({}).
"""
import os
import sys
import json
import time
import hashlib
import argparse
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, MODELS_DIR, REPORTS_DIR
from data_pipeline import (load_raw, clean, build_preprocessor, get_feature_frame, get_label,
                           get_screening_features, fit_transform_to_df, transform_to_df)
from eval_metrics import full_metric_set

CONFORMAL_MODEL_DIR = os.path.join(MODELS_DIR, "conformal")
EXPERIMENT_DIR = os.path.join(REPORTS_DIR, "experiments", "split_conformal")
SPLIT_SEED = 20260101
FRACTIONS = {"train": 0.6, "calibration": 0.2, "test": 0.2}


# ------------------------- lõi thuần toán học -------------------------
def conformal_scores(y_true, p1):
    """Score của nhãn thật: 1 - p_hat(y)."""
    y = np.asarray(y_true).astype(int)
    p1 = np.asarray(p1, dtype=float)
    return np.where(y == 1, 1.0 - p1, p1)


def finite_sample_qhat(scores, alpha):
    """Quantile hữu hạn mẫu chuẩn: phần tử thứ k=ceil((n+1)(1-alpha)). k>n ⇒ +inf."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha phải thuộc (0,1)")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("Tập calibration rỗng")
    if np.isnan(s).any():
        raise ValueError("score chứa NaN")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def prediction_sets(p1, q_hat):
    """Trả (in_set_0, in_set_1) boolean."""
    p1 = np.asarray(p1, dtype=float)
    if np.isnan(p1).any() or (p1 < 0).any() or (p1 > 1).any():
        raise ValueError("xác suất phải nằm trong [0,1] và không NaN")
    return (p1 <= q_hat), ((1.0 - p1) <= q_hat)


def set_status(in0, in1):
    """'negative' | 'positive' | 'uncertain' ({0,1}) | 'empty' ({}) — không gộp empty vào negative."""
    in0, in1 = np.asarray(in0), np.asarray(in1)
    out = np.full(in0.shape, "empty", dtype=object)
    out[in0 & ~in1] = "negative"
    out[~in0 & in1] = "positive"
    out[in0 & in1] = "uncertain"
    return out


def evaluate_sets(y_true, p1, q_hat):
    y = np.asarray(y_true).astype(int)
    in0, in1 = prediction_sets(p1, q_hat)
    return _evaluate_in0_in1(y, in0, in1)


def _evaluate_in0_in1(y, in0, in1):
    covered = np.where(y == 1, in1, in0)
    size = in0.astype(int) + in1.astype(int)
    n = len(y)
    res = {
        "n": int(n), "coverage": float(covered.mean()),
        "mean_set_size": float(size.mean()),
        "frac_singleton": float((size == 1).mean()),
        "frac_uncertain": float((size == 2).mean()),
        "frac_empty": float((size == 0).mean()),
    }
    for c, name in [(1, "positive"), (0, "negative")]:
        m = y == c
        res[f"coverage_class_{name}"] = float(covered[m].mean()) if m.any() else None
        res[f"n_class_{name}"] = int(m.sum())
    k = int(covered.sum())
    lo, hi = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0, stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    res["coverage_clopper_pearson_95"] = [float(lo), float(hi)]
    return res


def mondrian_qhats(y_cal, p_cal, alpha):
    """Class-conditional (Mondrian) Split Conformal: tính q_hat riêng cho mỗi lớp c in {0, 1}.
    Đảm bảo P(Y in C(X) | Y=c) >= 1-alpha dưới giả định exchangeability trong từng lớp."""
    y_cal = np.asarray(y_cal).astype(int)
    p_cal = np.asarray(p_cal, dtype=float)
    s_all = conformal_scores(y_cal, p_cal)
    return {
        0: finite_sample_qhat(s_all[y_cal == 0], alpha),
        1: finite_sample_qhat(s_all[y_cal == 1], alpha),
    }


def mondrian_prediction_sets(p1, q_hat_0, q_hat_1):
    """Tập dự đoán Mondrian: 0 in C(x) <=> p1 <= q_hat_0; 1 in C(x) <=> (1 - p1) <= q_hat_1."""
    p1 = np.asarray(p1, dtype=float)
    if np.isnan(p1).any() or (p1 < 0).any() or (p1 > 1).any():
        raise ValueError("xác suất phải nằm trong [0,1] và không NaN")
    return (p1 <= q_hat_0), ((1.0 - p1) <= q_hat_1)


def evaluate_mondrian_sets(y_true, p1, q_hat_0, q_hat_1):
    y = np.asarray(y_true).astype(int)
    in0, in1 = mondrian_prediction_sets(p1, q_hat_0, q_hat_1)
    return _evaluate_in0_in1(y, in0, in1)


def three_way_split(y, seed=SPLIT_SEED, fractions=FRACTIONS):
    """Chia phân tầng train/calibration/test rời nhau. Trả 3 mảng chỉ số."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    f_test = fractions["test"]
    f_cal = fractions["calibration"] / (1.0 - f_test)
    rest, test = train_test_split(idx, test_size=f_test, stratify=y, random_state=seed)
    train, cal = train_test_split(rest, test_size=f_cal, stratify=y[rest], random_state=seed + 1)
    assert not (set(train) & set(cal)) and not (set(train) & set(test)) and not (set(cal) & set(test))
    assert len(train) + len(cal) + len(test) == len(y)
    return np.sort(train), np.sort(cal), np.sort(test)


# ------------------------- pipeline dữ liệu thật -------------------------
def _load(disease, track, cleaning_policy="legacy_v2", return_frame=False):
    df = clean(disease, load_raw(disease), policy=cleaning_policy)
    if track == "screening":
        sc = get_screening_features(disease)
        if sc is None:
            raise ValueError(f"{disease}: không có Track A")
        num, cat = sc
    else:
        num = cat = None
    X = get_feature_frame(disease, df, num, cat).reset_index(drop=True)
    y = get_label(disease, df).values.astype(int)
    build = (lambda: build_preprocessor(disease, num, cat)) if track == "screening" else (lambda: build_preprocessor(disease))
    if return_frame:
        return X, y, build, df.reset_index(drop=True)
    return X, y, build


def _select_algorithm_on_train_only(Xtr, ytr, build, models, seed, inner=3):
    from train_models import make_model
    skf = StratifiedKFold(n_splits=inner, shuffle=True, random_state=seed)
    scores = {m: [] for m in models}
    for a, b in skf.split(Xtr, ytr):
        pp = build()
        A = pp.fit_transform(Xtr.iloc[a]); B = pp.transform(Xtr.iloc[b])
        A = A.toarray() if hasattr(A, "toarray") else A
        B = B.toarray() if hasattr(B, "toarray") else B
        for m in models:
            scores[m].append(roc_auc_score(ytr[b], make_model(m).fit(A, ytr[a]).predict_proba(B)[:, 1]))
    mean = {m: float(np.mean(v)) for m, v in scores.items()}
    return max(mean, key=mean.get), mean


def _covariate_shift_check(Zcal, Zte, seed=0):
    """AUC phân loại 'calibration vs test' từ đặc trưng: ~0.5 ⇒ không phát hiện khác biệt phân phối."""
    Z = np.vstack([Zcal, Zte]); d = np.r_[np.zeros(len(Zcal)), np.ones(len(Zte))]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pr = np.zeros(len(d))
    for a, b in skf.split(Z, d):
        pr[b] = LogisticRegression(max_iter=500).fit(Z[a], d[a]).predict_proba(Z[b])[:, 1]
    return float(roc_auc_score(d, pr))


def run_split_conformal(disease, track="full", alpha=0.10, seed=SPLIT_SEED, algorithm=None,
                        n_repeat_splits=20, out_dir=None, model_dir=None, log=print,
                        cleaning_policy="legacy_v2", candidate_models=None):
    from train_models import make_model
    from repeated_nested_cv import get_profile
    if cleaning_policy not in {"legacy_v2", "strict_v3"}:
        raise ValueError("cleaning_policy phải là 'legacy_v2' hoặc 'strict_v3'")
    tag = disease if track == "full" else f"{disease}_screening"
    if cleaning_policy != "legacy_v2":
        tag = f"{tag}_{cleaning_policy}"
    X, y, build, cleaned_df = _load(disease, track, cleaning_policy=cleaning_policy, return_frame=True)
    tr, cal, te = three_way_split(y, seed)
    Xtr, Xcal, Xte, ytr, ycal, yte = X.iloc[tr], X.iloc[cal], X.iloc[te], y[tr], y[cal], y[te]

    sel_scores = None
    if algorithm is None:
        models = list(candidate_models) if candidate_models is not None else get_profile(disease, "research")["models"]
        algorithm, sel_scores = _select_algorithm_on_train_only(Xtr, ytr, build, models, seed)
        log(f"  [{tag}] thuật toán chọn CHỈ trên train: {algorithm} {sel_scores}")
    pp = build()
    Atr = fit_transform_to_df(pp, Xtr)                    # fit CHỈ trên train
    model = make_model(algorithm).fit(Atr, ytr)           # mô hình đóng băng sau bước này
    Acal, Ate = transform_to_df(pp, Xcal), transform_to_df(pp, Xte)
    p_cal, p_te = model.predict_proba(Acal)[:, 1], model.predict_proba(Ate)[:, 1]

    q_hat = finite_sample_qhat(conformal_scores(ycal, p_cal), alpha)   # chỉ từ calibration
    cal_eval = evaluate_sets(ycal, p_cal, q_hat)
    test_eval = evaluate_sets(yte, p_te, q_hat)                         # test độc lập
    mq = mondrian_qhats(ycal, p_cal, alpha)
    mondrian_cal = evaluate_mondrian_sets(ycal, p_cal, mq[0], mq[1])
    mondrian_test = evaluate_mondrian_sets(yte, p_te, mq[0], mq[1])
    test_metrics = full_metric_set(yte, p_te)
    test_in0, test_in1 = prediction_sets(p_te, q_hat)
    test_size = test_in0.astype(int) + test_in1.astype(int)
    singleton = test_size == 1
    singleton_prediction = test_in1.astype(int)
    abstain = test_size != 1  # uncertain {0,1} and empty {} both abstain
    singleton_accuracy = float((singleton_prediction[singleton] == yte[singleton]).mean()) if singleton.any() else None
    shift_auc = _covariate_shift_check(Acal.values, Ate.values)
    ks = stats.ks_2samp(conformal_scores(ycal, p_cal), conformal_scores(yte, p_te))

    # Độ biến thiên coverage qua nhiều lần chia ngẫu nhiên (thuật toán cố định, KHÔNG refit chọn lại)
    rep = []
    for r in range(n_repeat_splits):
        s = seed + 17 * (r + 1)
        a, b, c = three_way_split(y, s)
        ppr = build(); A_ = fit_transform_to_df(ppr, X.iloc[a])
        mr = make_model(algorithm).fit(A_, y[a])
        pc = mr.predict_proba(transform_to_df(ppr, X.iloc[b]))[:, 1]
        pt = mr.predict_proba(transform_to_df(ppr, X.iloc[c]))[:, 1]
        qr = finite_sample_qhat(conformal_scores(y[b], pc), alpha)
        e = evaluate_sets(y[c], pt, qr)
        rep.append({"seed": s, "q_hat": qr, "coverage": e["coverage"], "mean_set_size": e["mean_set_size"],
                    "frac_empty": e["frac_empty"], "frac_uncertain": e["frac_uncertain"],
                    "coverage_class_positive": e["coverage_class_positive"],
                    "coverage_class_negative": e["coverage_class_negative"]})
    rep_df = pd.DataFrame(rep)
    out_dir = out_dir or EXPERIMENT_DIR
    model_dir = model_dir or CONFORMAL_MODEL_DIR
    os.makedirs(out_dir, exist_ok=True); os.makedirs(model_dir, exist_ok=True)

    meta = {
        "disease": disease, "track": track, "tag": tag, "alpha": alpha, "target_coverage": 1 - alpha,
        "method": "Split conformal (nonconformity = 1 - p_hat(y)), finite-sample quantile",
        "algorithm": algorithm, "algorithm_selection": ("inner 3-fold CV trên TRAIN split duy nhất" if sel_scores
                                                          else "chỉ định trước"),
        "algorithm_selection_candidates": (list(candidate_models) if candidate_models is not None else
                                            get_profile(disease, "research")["models"]),
        "algorithm_selection_scores": sel_scores,
        "split_seed": seed, "fractions": FRACTIONS,
        "cleaning_policy": cleaning_policy,
        "source_file": DISEASE_CONFIGS[disease]["raw_file"],
        "source_sha256": hashlib.sha256(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", DISEASE_CONFIGS[disease]["raw_file"]), "rb").read()).hexdigest(),
        "participant_id_column": DISEASE_CONFIGS[disease].get("participant_id_col"),
        "participant_id_unique": bool(cleaned_df[DISEASE_CONFIGS[disease]["participant_id_col"]].is_unique) if DISEASE_CONFIGS[disease].get("participant_id_col") else None,
        "git_commit": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(__file__)), capture_output=True, text=True).stdout.strip() or "unavailable",
        "n_train": int(len(tr)), "n_calibration": int(len(cal)), "n_test": int(len(te)),
        "index_sha256": {k: hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()[:16]
                         for k, v in {"train": tr, "calibration": cal, "test": te}.items()},
        "q_hat": q_hat,
        "calibration_coverage": cal_eval["coverage"],
        "independent_test": {**test_eval, "classification_metrics": test_metrics,
                             "abstain_policy": "Predict only singleton sets; abstain on uncertain {0,1} and empty {}.",
                             "abstain_rate": float(abstain.mean()),
                             "singleton_rate": float(singleton.mean()),
                             "singleton_accuracy": singleton_accuracy},
        "calibration_eval": cal_eval,
        "mondrian": {
            "algorithm": "Class-conditional (Mondrian) Split Conformal: separate finite-sample q_hat_c per class c in {0,1}",
            "q_hat_class_0": mq[0], "q_hat_class_1": mq[1],
            "calibration_eval": mondrian_cal,
            "independent_test": mondrian_test,
        },
        "exchangeability_checks": {
            "calibration_vs_test_domain_classifier_auc": shift_auc,
            "ks_statistic_scores": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "note": ("Kiểm tra chỉ có thể BÁC BỎ (không chứng minh) exchangeability. Chia ngẫu nhiên trong cùng "
                     "dataset làm giả định đúng theo thiết kế; không áp dụng cho quần thể khác."),
        },
        "repeated_random_splits": ({
            "n_splits": n_repeat_splits, "algorithm_fixed": algorithm,
            "coverage_mean": float(rep_df["coverage"].mean()), "coverage_sd": float(rep_df["coverage"].std(ddof=1)) if len(rep_df) > 1 else None,
            "coverage_min": float(rep_df["coverage"].min()), "coverage_max": float(rep_df["coverage"].max()),
            "mean_set_size_mean": float(rep_df["mean_set_size"].mean()),
            "frac_empty_mean": float(rep_df["frac_empty"].mean()),
            "frac_uncertain_mean": float(rep_df["frac_uncertain"].mean()),
            "coverage_class_positive_mean": float(rep_df["coverage_class_positive"].mean()),
            "coverage_class_negative_mean": float(rep_df["coverage_class_negative"].mean()),
            "note": ("Các split lặp chỉ là sensitivity; test của split lặp có thể trùng với train của split chính."),
        } if n_repeat_splits > 0 else {"n_splits": 0, "status": "not_run; primary inference uses one independent calibration and locked test split"}),
        "limitations": [
            "Đảm bảo marginal coverage chỉ ở mức trung bình trên dữ liệu exchangeable; không đảm bảo theo từng lớp/nhóm con.",
            "Không áp dụng cho bệnh nhân từ quần thể khác (dịch chuyển phân phối).",
            "Mô hình đóng băng được huấn luyện trên 60% dữ liệu; khác với mô hình triển khai (100% dữ liệu).",
            "Tập rỗng {} là kết quả riêng biệt, không phải 'âm tính'.",
        ],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rep_df.to_csv(os.path.join(out_dir, f"{tag}_repeated_splits.csv"), index=False)
    os.makedirs(out_dir, exist_ok=True)
    # Persist exact row membership and the same locked test predictions used by conformal/fairness/robustness.
    np.savez_compressed(os.path.join(out_dir, f"{tag}_split_indices_and_predictions.npz"),
                        train_idx=tr, calibration_idx=cal, test_idx=te,
                        y_cal=ycal, p_cal=p_cal, y_test=yte, p_test=p_te)
    test_frame = Xte.reset_index(drop=True).copy()
    test_frame["y_true"] = yte
    test_frame["p_positive"] = p_te
    test_frame["pred_0_5"] = (p_te >= 0.5).astype(int)
    test_frame["conformal_set_size"] = test_size
    test_frame["conformal_status"] = set_status(test_in0, test_in1)
    meta_cols = [c for c in ["SEQN", "Cycle", "RIAGENDR", "RIDRETH1", "RIDAGEYR", "RIDAGEYR", "WTMEC4YR", "SDMVSTRA", "SDMVPSU"] if c in cleaned_df.columns]
    for c in meta_cols:
        test_frame[c] = cleaned_df.iloc[te][c].to_numpy()
    test_frame.to_csv(os.path.join(out_dir, f"{tag}_locked_test_predictions.csv"), index=False)
    # Reliability diagram from the locked test only; descriptive internal-validation plot.
    obs, pred = calibration_curve(yte, p_te, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(pred, obs, marker="o", linewidth=1.7, label="Locked test")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event fraction", title=f"Calibration - {tag}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{tag}_locked_test_calibration.png"), dpi=180); plt.close(fig)
    with open(os.path.join(out_dir, f"{tag}_split_conformal.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=float)
    # Lưu RIÊNG: model + preprocessor, calibration metadata + q_hat
    joblib.dump({"preprocessor": pp, "model": model, "algorithm": algorithm, "tag": tag},
                os.path.join(model_dir, f"{tag}_frozen_model.pkl"))
    with open(os.path.join(model_dir, f"{tag}_calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "alpha": alpha, "q_hat": q_hat, "n_calibration": int(len(cal)),
                   "calibration_coverage": cal_eval["coverage"],
                   "independent_test_coverage": test_eval["coverage"], "n_test": int(len(te)),
                   "split_seed": seed, "index_sha256": meta["index_sha256"],
                   "model_file": f"{tag}_frozen_model.pkl", "algorithm": algorithm,
                   "timestamp_utc": meta["timestamp_utc"]}, f, indent=1)
    log(f"  [{tag}] q_hat={q_hat:.4f} | cal cov={cal_eval['coverage']:.4f} | TEST cov={test_eval['coverage']:.4f} "
        f"| size={test_eval['mean_set_size']:.3f} sing={test_eval['frac_singleton']:.3f} unc={test_eval['frac_uncertain']:.3f} empty={test_eval['frac_empty']:.3f}")
    return meta


class FrozenConformalPredictor:
    """Tải mô hình đóng băng + q_hat để dự đoán tập cho bệnh nhân mới. KHÔNG refit, KHÔNG đổi q_hat."""
    def __init__(self, tag, model_dir=None):
        model_dir = model_dir or CONFORMAL_MODEL_DIR
        cal_path = os.path.join(model_dir, f"{tag}_calibration.json")
        if not os.path.exists(cal_path):
            raise FileNotFoundError(f"Thiếu artifact conformal '{tag}'. Chạy: python src/split_conformal.py")
        self.cal = json.load(open(cal_path, encoding="utf-8"))
        bundle = joblib.load(os.path.join(model_dir, self.cal["model_file"]))
        self.pp, self.model, self.q_hat = bundle["preprocessor"], bundle["model"], float(self.cal["q_hat"])

    def predict(self, row_df):
        p = float(self.model.predict_proba(transform_to_df(self.pp, row_df))[0, 1])
        in0, in1 = prediction_sets(np.array([p]), self.q_hat)
        return {"frozen_model_probability": p, "status": str(set_status(in0, in1)[0]),
                "set": [int(c) for c, f in ((0, in0[0]), (1, in1[0])) if f], "q_hat": self.q_hat}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default=None)
    ap.add_argument("--track", default="full")
    ap.add_argument("--repeat-splits", type=int, default=20)
    ap.add_argument("--cleaning-policy", default="legacy_v2", choices=["legacy_v2", "strict_v3"])
    a = ap.parse_args()
    jobs = [(a.disease, a.track)] if a.disease else [
        ("hypertension_nhanes", "full"), ("cardio", "full"), ("diabetes", "full"), ("hypertension", "full"),
        ("diabetes", "screening"), ("cardio", "screening")]
    for d, t in jobs:
        run_split_conformal(d, t, n_repeat_splits=a.repeat_splits,
                            cleaning_policy=a.cleaning_policy,
                            log=lambda m: print(m, flush=True))
