"""
repeated_nested_cv.py
=====================
REPEATED NESTED STRATIFIED CROSS-VALIDATION (revision V2, Phase 1 + Phase 6 baselines).

Mục đích: đo biến thiên của TOÀN BỘ quy trình (chia fold + chọn mô hình + huấn luyện),
thay vì chỉ bootstrap các dự đoán OOF đã có.

Thiết kế cho mỗi repeat r (seed_r = base_seed + 1000*r):
  - Outer StratifiedKFold(k, shuffle, seed_r).
  - Trong mỗi outer fold: inner StratifiedKFold(seed_r + outer_idx) chỉ trên outer-train để chọn
    thuật toán (ROC-AUC trung bình). Preprocessor luôn fit lại chỉ trên phần train tương ứng.
  - Cũng fit MỌI thuật toán + baseline (Majority, Age-only, Age+BMI) trên outer-train và dự đoán
    outer-test => cho phép so sánh GHÉP CẶP trên cùng fold. Các mô hình này KHÔNG tham gia chọn.
  - Mỗi quan sát nhận đúng 1 dự đoán/mô hình/repeat từ mô hình không huấn luyện trên nó.
Lưu: seed, fold, repeat, mô hình được chọn, điểm inner; checkpoint theo từng repeat (resume được).

Hai chế độ (xem MODES / RESEARCH_PROFILES). Kết quả QUICK không bao giờ được dùng làm kết quả chính thức.

Chạy: python src/repeated_nested_cv.py --disease cardio --mode research [--track screening] [--repeats N]
"""
import os
import sys
import json
import time
import hashlib
import platform
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR, MODEL_ZOO
from data_pipeline import (load_raw, clean, build_preprocessor, get_feature_frame, get_label,
                           get_screening_features)
from eval_metrics import full_metric_set, METRIC_NAMES
from stat_tests import nadeau_bengio_ttest, corrected_mean_ci, holm_adjust

EXPERIMENT_ROOT = os.path.join(REPORTS_DIR, "experiments", "repeated_nested_cv")
BASELINES = ["Majority", "AgeOnly_LR", "AgeBMI_LR"]
BASE_SEED = 42

# --- Khai báo trước (pre-registered) -------------------------------------
MODES = {
    "quick": {"outer": 3, "inner": 2, "repeats": 2, "models": ["LogisticRegression", "LightGBM"],
              "official": False,
              "note": "Chỉ kiểm thử chức năng. KHÔNG đưa vào kết quả chính thức."},
    "research": {"outer": 5, "inner": 3, "repeats": 5, "models": list(MODEL_ZOO), "official": True,
                 "note": "Cấu hình nghiên cứu của đợt revision V2 (không phải 'full' tối đa)."},
}
# Hypertension Kaggle: bỏ RandomForest (≈44s/fit) và chỉ 3 repeats do giới hạn 1 CPU.
RESEARCH_OVERRIDES = {
    "hypertension": {"repeats": 3, "models": [m for m in MODEL_ZOO if m != "RandomForest"]},
}
# Cặp so sánh định nghĩa trước: mô hình phức tạp vs baseline đơn giản (LogisticRegression).
REFERENCE_MODEL = "LogisticRegression"
# So sánh với baseline lâm sàng đơn giản cũng định nghĩa trước: NESTED-SELECTED vs AgeBMI_LR.


def get_profile(disease, mode, repeats=None, ignore_overrides=False):
    prof = dict(MODES[mode])
    if mode == "research" and not ignore_overrides:
        prof.update(RESEARCH_OVERRIDES.get(disease, {}))
    if repeats is not None:
        prof["repeats"] = int(repeats)
        prof["official"] = prof["official"] and (repeats == MODES[mode]["repeats"] or
                                                 (not ignore_overrides and
                                                  repeats == RESEARCH_OVERRIDES.get(disease, {}).get("repeats")))
    return prof


def _make_model(name):
    from train_models import make_model  # import trễ: tránh nạp xgboost/catboost khi không cần
    return make_model(name)


def _git_commit():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(__file__)),
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def _git_dirty():
    import subprocess
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=os.path.dirname(os.path.dirname(__file__)),
                                        text=True, stderr=subprocess.DEVNULL)
        return bool(status.strip())
    except Exception:
        return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _env():
    import sklearn, scipy
    out = {"python": platform.python_version(), "platform": platform.platform(),
           "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
           "scipy": scipy.__version__}
    for mod in ["xgboost", "lightgbm", "catboost"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not installed"
    return out


def _baseline_columns(disease, X):
    smap = DISEASE_CONFIGS[disease]["shared_map"]
    age = smap.get("age_years")
    bmi = smap.get("bmi")
    return (age if age in X.columns else None), (bmi if bmi in X.columns else None)


def _fit_baseline(name, disease, Xtr, ytr, Xte):
    """Trả xác suất lớp 1 cho Majority / AgeOnly_LR / AgeBMI_LR. None nếu cột không có."""
    if name == "Majority":
        m = DummyClassifier(strategy="prior").fit(np.zeros((len(Xtr), 1)), ytr)
        return m.predict_proba(np.zeros((len(Xte), 1)))[:, 1]
    age, bmi = _baseline_columns(disease, Xtr)
    cols = [age] if name == "AgeOnly_LR" else [age, bmi]
    if any(c is None for c in cols):
        return None
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=1000))])
    pipe.fit(Xtr[cols], ytr)
    return pipe.predict_proba(Xte[cols])[:, 1]


def _to_dense(a):
    return a.toarray() if hasattr(a, "toarray") else a


def feature_profile_groups(X):
    """Stable row-group labels for exact predictor profiles.

    This is NOT a person/participant identifier. It is a sensitivity-analysis
    grouping key intended to keep identical predictor vectors in one CV fold.
    Rows with the same predictors but conflicting labels are retained.
    """
    normalized = X.astype("string").fillna("<NA>")
    return pd.util.hash_pandas_object(normalized, index=False).astype("uint64").astype(str).to_numpy()


def _splitter(n_splits, seed, grouping_strategy="none"):
    if grouping_strategy == "exact_feature_vector":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _fast_stratified_group_splits(X, y, groups, n_splits, seed):
    """Fast deterministic stratified group assignment for large mostly-singleton groups.

    Exact-profile grouping can create ~100k groups, most of which contain one row.
    sklearn's generic StratifiedGroupKFold is unnecessarily expensive in that case.
    This allocator first assigns multi-row groups greedily by class-count/size balance,
    then distributes singleton rows within each class to the currently lightest fold.
    No group is split across folds. This remains a sensitivity splitter, not a
    patient-level splitter unless `groups` are genuine participant identifiers.
    """
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups).astype(str)
    codes, uniques = pd.factorize(groups, sort=False)
    k = int(n_splits)
    if len(uniques) == len(y):
        return list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y))
    # Stable member lists for each group code.
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    ends = np.r_[starts[1:], len(order)]
    multi = []
    singleton = []
    rng = np.random.default_rng(seed)
    for a, b in zip(starts, ends):
        idx = order[a:b]
        if len(idx) > 1:
            cnt = np.bincount(y[idx], minlength=2)
            multi.append((idx, cnt))
        else:
            singleton.append(int(idx[0]))
    total_class = np.bincount(y, minlength=2).astype(float)
    target_class = total_class / k
    target_size = len(y) / k
    fold_class = np.zeros((k, 2), dtype=float)
    fold_size = np.zeros(k, dtype=float)
    fold_rows = [[] for _ in range(k)]
    if multi:
        # Sort larger/more imbalanced profiles first; randomize only ties.
        tie = {i: float(rng.random()) for i in range(len(multi))}
        indexed = list(enumerate(multi))
        indexed.sort(key=lambda z: (-len(z[1][0]), -int(max(z[1][1])), tie[z[0]]))
        for _, (idx, cnt) in indexed:
            scores = []
            for f in range(k):
                new_class = fold_class.copy(); new_class[f] += cnt
                new_size = fold_size.copy(); new_size[f] += len(idx)
                class_err = np.sum(((new_class - target_class) / np.maximum(target_class, 1.0)) ** 2)
                size_err = np.sum(((new_size - target_size) / max(target_size, 1.0)) ** 2)
                scores.append(class_err + 0.15 * size_err + rng.random() * 1e-10)
            chosen = int(np.argmin(scores))
            fold_rows[chosen].extend(idx.tolist())
            fold_class[chosen] += cnt
            fold_size[chosen] += len(idx)
    # Distribute remaining unique rows by class to restore stratification.
    singleton = np.asarray(singleton, dtype=int)
    for cls in (0, 1):
        idx = singleton[y[singleton] == cls].copy()
        rng.shuffle(idx)
        for row_idx in idx:
            # Prefer the fold with the smallest count for this class; break ties by
            # the overall sample size, then a deterministic tiny random perturbation.
            scores = (fold_class[:, cls] / max(target_class[cls], 1.0)
                      + 0.05 * fold_size / max(target_size, 1.0)
                      + rng.random(k) * 1e-10)
            chosen = int(np.argmin(scores))
            fold_rows[chosen].append(int(row_idx))
            fold_class[chosen, cls] += 1
            fold_size[chosen] += 1
    all_rows = np.concatenate([np.asarray(x, dtype=int) for x in fold_rows]) if fold_rows else np.array([], dtype=int)
    if len(all_rows) != len(y) or len(np.unique(all_rows)) != len(y):
        raise RuntimeError("Grouped splitter did not assign every row exactly once")
    splits = []
    all_idx = np.arange(len(y))
    duplicate_codes = np.flatnonzero(np.bincount(codes) > 1)
    for f in range(k):
        te = np.sort(np.asarray(fold_rows[f], dtype=int))
        tr = np.setdiff1d(all_idx, te, assume_unique=True)
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            raise ValueError(f"Grouped fold {f} has only one outcome class; reduce n_splits or review groups")
        # Singleton groups cannot overlap; explicitly verify only duplicated groups.
        if duplicate_codes.size:
            tr_dup = np.unique(codes[tr][np.isin(codes[tr], duplicate_codes)])
            te_dup = np.unique(codes[te][np.isin(codes[te], duplicate_codes)])
            if np.intersect1d(tr_dup, te_dup, assume_unique=True).size:
                raise RuntimeError("A group was split across train/test")
        splits.append((tr, te))
    return splits


def _split(splitter, X, y, groups=None):
    if groups is None:
        return splitter.split(X, y)
    # Both outer and inner CV use exactly the same group-aware algorithm.
    return _fast_stratified_group_splits(X, y, groups, splitter.n_splits, splitter.random_state)


def run_one_repeat(X, y, disease, build_pre, model_names, outer, inner, seed, log=print,
                   groups=None, grouping_strategy="none"):

    """Một repeat Nested CV. Trả (record dict, arrays dict)."""
    n = len(y)
    outer_splitter = _splitter(outer, seed, grouping_strategy)
    names_all = list(model_names) + BASELINES
    probs = {m: np.full(n, np.nan) for m in names_all}
    nested = np.full(n, np.nan)
    fold_id = np.full(n, -1)
    folds = []
    split_arrays = {}
    outer_groups = groups
    outer_splits = _split(outer_splitter, X, y, outer_groups)
    for o, (tr, te) in enumerate(outer_splits):
        split_arrays[f"outer_{o}_train_idx"] = np.asarray(tr, dtype=np.int64)
        split_arrays[f"outer_{o}_test_idx"] = np.asarray(te, dtype=np.int64)
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        # ---- inner CV: chỉ trên outer-train; group không được rò qua inner folds ----
        inner_splitter = _splitter(inner, seed + o + 1, grouping_strategy)
        inner_groups = outer_groups[tr] if outer_groups is not None else None
        inner_scores = {m: [] for m in model_names}
        for j, (itr, iva) in enumerate(_split(inner_splitter, Xtr, ytr, inner_groups)):
            split_arrays[f"inner_outer_{o}_fold_{j}_train_idx"] = np.asarray(tr[itr], dtype=np.int64)
            split_arrays[f"inner_outer_{o}_fold_{j}_valid_idx"] = np.asarray(tr[iva], dtype=np.int64)
            pp = build_pre()
            A = _to_dense(pp.fit_transform(Xtr.iloc[itr]))
            B = _to_dense(pp.transform(Xtr.iloc[iva]))
            for m in model_names:
                mdl = _make_model(m).fit(A, ytr[itr])
                inner_scores[m].append(roc_auc_score(ytr[iva], mdl.predict_proba(B)[:, 1]))
        inner_mean = {m: float(np.mean(v)) for m, v in inner_scores.items()}
        selected = max(inner_mean, key=inner_mean.get)
        # ---- outer: fit mọi mô hình trên outer-train (cho so sánh ghép cặp) ----
        pp = build_pre()
        A = _to_dense(pp.fit_transform(Xtr))
        B = _to_dense(pp.transform(Xte))
        for m in model_names:
            probs[m][te] = _make_model(m).fit(A, ytr).predict_proba(B)[:, 1]
        for b in BASELINES:
            p = _fit_baseline(b, disease, Xtr, ytr, Xte)
            if p is not None:
                probs[b][te] = p
        nested[te] = probs[selected][te]
        fold_id[te] = o
        rec = {"outer_fold": o + 1, "n_train": int(len(tr)), "n_test": int(len(te)),
               "selected_model": selected, "inner_mean_auc": inner_mean, "per_model": {}}
        for m in names_all:
            if np.isnan(probs[m][te]).any():
                continue
            rec["per_model"][m] = full_metric_set(yte, probs[m][te])
        rec["nested_selected"] = full_metric_set(yte, probs[selected][te])
        folds.append(rec)
        log(f"    outer {o + 1}/{outer}: chọn {selected} (inner AUC {inner_mean[selected]:.4f}) "
            f"-> outer AUC {rec['nested_selected']['roc_auc']:.4f}")
    if np.isnan(nested).any():
        raise RuntimeError("Có quan sát chưa được dự đoán — lỗi thiết kế CV")
    record = {"seed": seed, "folds": folds, "pooled_nested": full_metric_set(y, nested),
              "pooled_per_model_auc": {m: float(roc_auc_score(y, probs[m]))
                                       for m in names_all if not np.isnan(probs[m]).any()}}
    arrays = {"nested_prob": nested, "fold_id": fold_id}
    arrays.update(split_arrays)
    arrays.update({f"prob_{m}": probs[m] for m in names_all if not np.isnan(probs[m]).any()})
    return record, arrays


def _load_xy(disease, track, cleaning_policy="legacy_v2", return_frame=False):
    df = clean(disease, load_raw(disease), policy=cleaning_policy)
    if track == "screening":
        sc = get_screening_features(disease)
        if sc is None:
            raise ValueError(f"{disease} không có Track A (screening)")
        num, cat = sc
        X = get_feature_frame(disease, df, num, cat)
        build = lambda: build_preprocessor(disease, num, cat)
    else:
        X = get_feature_frame(disease, df)
        build = lambda: build_preprocessor(disease)
    y = get_label(disease, df).values.astype(int)
    X = X.reset_index(drop=True)
    if return_frame:
        return X, y, build, df.reset_index(drop=True)
    return X, y, build


def run_repeated_nested_cv(disease, mode="research", track="full", repeats=None,
                           out_root=None, resume=True, log=print,
                           cleaning_policy="legacy_v2", grouping_strategy="none",
                           ignore_overrides=False):
    if cleaning_policy not in {"legacy_v2", "strict_v3"}:
        raise ValueError("cleaning_policy phải là 'legacy_v2' hoặc 'strict_v3'")
    if grouping_strategy not in {"none", "exact_feature_vector", "participant_id"}:
        raise ValueError("grouping_strategy phải là none, exact_feature_vector hoặc participant_id")
    prof = get_profile(disease, mode, repeats, ignore_overrides=ignore_overrides)
    tag = disease if track == "full" else f"{disease}_screening"
    # Tách thư mục strict khỏi artifact legacy; tuyệt đối không ghi đè kết quả
    # cũ bằng thí nghiệm dùng chính sách làm sạch khác.
    run_mode = mode if cleaning_policy == "legacy_v2" else f"{mode}_{cleaning_policy}"
    if grouping_strategy != "none":
        run_mode = f"{run_mode}_group_{grouping_strategy}"
    out_dir = os.path.join(out_root or EXPERIMENT_ROOT, run_mode, tag)
    os.makedirs(out_dir, exist_ok=True)
    X, y, build, cleaned_df = _load_xy(disease, track, cleaning_policy=cleaning_policy, return_frame=True)
    if grouping_strategy == "exact_feature_vector":
        groups = feature_profile_groups(X)
        grouping_scope_note = "Exact identical predictor vectors are kept in the same fold; this is not person/family/clinic/temporal grouping."
    elif grouping_strategy == "participant_id":
        id_col = DISEASE_CONFIGS[disease].get("participant_id_col")
        if not id_col or id_col not in cleaned_df.columns:
            raise ValueError(f"{disease}: không có participant_id_col đáng tin cậy để group")
        if cleaned_df[id_col].isna().any():
            raise ValueError(f"{id_col} có missing; không thể dùng participant-level split")
        groups = cleaned_df[id_col].astype(str).to_numpy()
        grouping_scope_note = f"Participant-level groups from {id_col}; verify uniqueness/repeated records in the manifest."
    else:
        groups = None
        grouping_scope_note = "No grouping; stratified folds at row level."
    raw_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", DISEASE_CONFIGS[disease]["raw_file"])
    data_sha = _sha256_file(raw_path)
    participant_col = DISEASE_CONFIGS[disease].get("participant_id_col")
    participant_unique = (bool(cleaned_df[participant_col].is_unique) if participant_col and participant_col in cleaned_df else None)
    config = {"disease": disease, "track": track, "mode": mode,
              "cleaning_policy": cleaning_policy, "grouping_strategy": grouping_strategy,
              "grouping_scope_note": grouping_scope_note,
              "git_commit": _git_commit(), "git_dirty_at_start": _git_dirty(),
              "raw_data_file": DISEASE_CONFIGS[disease]["raw_file"], "raw_data_sha256": data_sha,
              "n_features": int(X.shape[1]), "features": list(X.columns),
              "participant_id_column": participant_col, "participant_id_unique": participant_unique,
              "base_seed": BASE_SEED,
              "outer_splits": prof["outer"], "inner_splits": prof["inner"],
              "repeats_planned": prof["repeats"], "models": prof["models"], "baselines": BASELINES,
              "reference_model": REFERENCE_MODEL, "n": int(len(y)), "positive_rate": float(y.mean()),
              "is_official_configuration": bool(prof["official"] and cleaning_policy == "legacy_v2" and grouping_strategy == "none"),
              "full_spec_no_overrides": bool(ignore_overrides),
              "note": prof["note"], "selection_metric": "inner mean ROC-AUC", "threshold_for_f1_sens_spec": 0.5}
    # Preserve the historical config hash for default legacy runs so existing
    # checkpoints remain resumable. Sensitivity variants get distinct hashes.
    hash_keys = ["disease", "track", "mode", "base_seed", "outer_splits", "inner_splits", "models", "n", "raw_data_sha256"]
    if cleaning_policy != "legacy_v2":
        hash_keys.append("cleaning_policy")
    if grouping_strategy != "none":
        hash_keys.append("grouping_strategy")
    cfg_hash = hashlib.sha256(json.dumps({k: config[k] for k in hash_keys},
                                         sort_keys=True).encode()).hexdigest()[:16]
    config["config_hash"] = cfg_hash
    cfg_path = os.path.join(out_dir, "configuration.json")
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path, encoding="utf-8"))
        if old.get("config_hash") != cfg_hash:
            raise RuntimeError(f"Thư mục {out_dir} chứa kết quả với cấu hình khác (hash {old.get('config_hash')} != {cfg_hash}). "
                               "Xóa/đổi thư mục trước khi chạy lại.")
    all_done = resume and os.path.exists(cfg_path) and all(
        os.path.exists(os.path.join(out_dir, f"repeat_{r}.json")) for r in range(prof["repeats"])
    )
    if not all_done:
        config["environment"] = _env()
        config["environment"]["git_commit"] = _git_commit()
        config["sample_order_sha256"] = hashlib.sha256(
            pd.util.hash_pandas_object(cleaned_df, index=False).values.tobytes()
        ).hexdigest()
        index_map = pd.DataFrame({"row_index": np.arange(len(cleaned_df)), "outcome": y})
        if participant_col and participant_col in cleaned_df:
            index_map[participant_col] = cleaned_df[participant_col].values
        if DISEASE_CONFIGS[disease].get("survey_weight_col") in cleaned_df.columns:
            wc = DISEASE_CONFIGS[disease]["survey_weight_col"]
            index_map[wc] = cleaned_df[wc].values
        index_map.to_csv(os.path.join(out_dir, "sample_order_index_map.csv"), index=False)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=1)

    errors = []
    for r in range(prof["repeats"]):
        rp = os.path.join(out_dir, f"repeat_{r}.json")
        if resume and os.path.exists(rp):
            log(f"  [{tag}] repeat {r}: đã có checkpoint, bỏ qua")
            continue
        seed = BASE_SEED + 1000 * r
        t0 = time.time()
        log(f"  [{tag}] repeat {r + 1}/{prof['repeats']} (seed={seed})")
        try:
            rec, arr = run_one_repeat(X, y, disease, build, prof["models"], prof["outer"], prof["inner"], seed, log,
                                      groups=groups, grouping_strategy=grouping_strategy)
        except Exception as e:  # ghi log lỗi, không dừng toàn bộ
            errors.append({"repeat": r, "seed": seed, "error": repr(e)})
            with open(os.path.join(out_dir, "errors.json"), "w", encoding="utf-8") as f:
                json.dump(errors, f, indent=1)
            log(f"    LỖI repeat {r}: {e!r}")
            continue
        rec.update({"repeat": r, "seconds": round(time.time() - t0, 1),
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        np.savez_compressed(os.path.join(out_dir, f"repeat_{r}_probs.npz"), **arr)
        with open(rp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        os.replace(rp + ".tmp", rp)  # ghi nguyên tử: checkpoint không bao giờ dở dang
        log(f"    xong repeat {r + 1} trong {rec['seconds']}s | pooled nested AUC={rec['pooled_nested']['roc_auc']:.4f}")
    return summarize_repeated(out_dir)


def summarize_repeated(out_dir):
    """Tổng hợp mọi checkpoint trong out_dir thành summary.json + results.csv."""
    config = json.load(open(os.path.join(out_dir, "configuration.json"), encoding="utf-8"))
    recs = []
    for r in range(config["repeats_planned"]):
        p = os.path.join(out_dir, f"repeat_{r}.json")
        if os.path.exists(p):
            recs.append(json.load(open(p, encoding="utf-8")))
    n_ok = len(recs)
    summary = {"configuration": config, "repeats_planned": config["repeats_planned"],
               "repeats_completed": n_ok,
               "status": "COMPLETE" if n_ok == config["repeats_planned"] else
                         ("NOT COMPLETED" if n_ok == 0 else "PARTIAL"),
               "is_official": bool(config["is_official_configuration"]) and n_ok == config["repeats_planned"]}
    if n_ok == 0:
        _dump(out_dir, summary)
        return summary
    k = config["outer_splits"]
    # ---- chỉ số mô hình được chọn (nested) ----
    fold_rows, pooled_rows = [], []
    for rec in recs:
        pooled_rows.append({"repeat": rec["repeat"], "seed": rec["seed"], **rec["pooled_nested"]})
        for f in rec["folds"]:
            fold_rows.append({"repeat": rec["repeat"], "seed": rec["seed"], "outer_fold": f["outer_fold"],
                              "n_train": f["n_train"], "n_test": f["n_test"],
                              "selected_model": f["selected_model"], **f["nested_selected"]})
    fdf, pdf = pd.DataFrame(fold_rows), pd.DataFrame(pooled_rows)
    n_train, n_test = float(fdf["n_train"].mean()), float(fdf["n_test"].mean())
    metrics = {}
    for m in METRIC_NAMES:
        ci = corrected_mean_ci(fdf[m].values, n_train, n_test)
        metrics[m] = {
            "mean_over_repeats_pooled": float(pdf[m].mean()),
            "sd_over_repeats_pooled": float(pdf[m].std(ddof=1)) if n_ok > 1 else None,
            "fold_level_mean": ci["mean"], "fold_level_sd": ci.get("sd"),
            "corrected_ci_lower": ci["ci_lower"], "corrected_ci_upper": ci["ci_upper"],
            "n_fold_estimates": ci["n_resamples"],
        }
    summary["nested_selected_model_metrics"] = metrics
    summary["ci_method"] = ("Khoảng tin cậy 95% t-interval cho trung bình chỉ số theo (repeat,fold) với phương sai "
                            "hiệu chỉnh Nadeau-Bengio (1/J + n_test/n_train). 'sd_over_repeats_pooled' là SD giữa các "
                            "repeat và KHÔNG phải sai số chuẩn của hiệu năng tổng quát (các repeat dùng lại cùng dữ liệu).")
    summary["limitations"] = [
        "Mọi repeat dùng cùng một bộ dữ liệu hữu hạn: CI không bao phủ biến thiên do lấy mẫu quần thể mới/ khác biệt tập dân số.",
        "Hiệu chỉnh Nadeau-Bengio là xấp xỉ; độ bao phủ thực tế của CI không được kiểm chứng bằng mô phỏng ở đây.",
        "Ngưỡng 0.5 cho F1/Sens/Spec không được tối ưu; một số mô hình dùng class_weight nên xác suất không hiệu chuẩn.",
        "Không phải kiểm chứng lâm sàng hay ngoại kiểm độc lập.",
    ]
    sel = fdf["selected_model"].value_counts().to_dict()
    summary["selection_counts_over_all_outer_folds"] = {k_: int(v) for k_, v in sel.items()}
    # ---- so sánh ghép cặp định nghĩa trước ----
    rows = []
    for rec in recs:
        for f in rec["folds"]:
            row = {"repeat": rec["repeat"], "outer_fold": f["outer_fold"], "n_train": f["n_train"], "n_test": f["n_test"]}
            for m, v in f["per_model"].items():
                row[f"auc_{m}"] = v["roc_auc"]
            rows.append(row)
    adf = pd.DataFrame(rows)
    comps = []
    if f"auc_{REFERENCE_MODEL}" in adf:
        for m in [c[4:] for c in adf.columns if c.startswith("auc_")]:
            if m in (REFERENCE_MODEL,) or m in BASELINES:
                continue
            d = adf[f"auc_{m}"] - adf[f"auc_{REFERENCE_MODEL}"]
            t = nadeau_bengio_ttest(d.values, adf["n_train"].mean(), adf["n_test"].mean())
            comps.append({"model_a": m, "model_b": REFERENCE_MODEL, "metric": "roc_auc", **t})
        adj = holm_adjust([c["p_value"] for c in comps]) if comps else []
        for c, a in zip(comps, adj):
            c["p_value_holm"] = a
            c["family"] = f"{len(comps)} cặp định nghĩa trước (mỗi mô hình vs {REFERENCE_MODEL}), Holm"
            if c["p_value_holm"] < 0.05:
                c["conclusion"] = (f"{c['model_a']} có AUC {'THẤP' if c['mean_diff'] < 0 else 'CAO'} hơn {c['model_b']} "
                                   "có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này")
            else:
                c["conclusion"] = "KHÔNG đủ bằng chứng về khác biệt AUC sau hiệu chỉnh đa kiểm định"
    summary["paired_comparisons_vs_reference"] = comps
    # ---- baseline: AUC theo fold ----
    base = {}
    for b in BASELINES + list(config["models"]):
        col = f"auc_{b}"
        if col in adf:
            ci = corrected_mean_ci(adf[col].values, adf["n_train"].mean(), adf["n_test"].mean())
            base[b] = {"mean_fold_auc": ci["mean"], "ci_lower": ci["ci_lower"], "ci_upper": ci["ci_upper"],
                       "sd": ci.get("sd")}
    summary["per_model_fold_auc"] = base
    # Full fold-level metric estimates and corrected intervals for every fixed model/baseline.
    full_metric_summary = {}
    for m in [b for b in BASELINES if f"auc_{b}" in adf] + [m for m in config["models"] if f"auc_{m}" in adf]:
        vals = [f.get("per_model", {}).get(m) for rec in recs for f in rec["folds"]]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        full_metric_summary[m] = {}
        for metric in METRIC_NAMES:
            metric_values = [v[metric] for v in vals if metric in v and np.isfinite(v[metric])]
            if not metric_values:
                continue
            ci = corrected_mean_ci(np.asarray(metric_values), n_train, n_test)
            full_metric_summary[m][metric] = {
                "fold_level_mean": ci["mean"], "fold_level_sd": ci.get("sd"),
                "corrected_ci_lower": ci["ci_lower"], "corrected_ci_upper": ci["ci_upper"],
                "n_fold_estimates": ci["n_resamples"],
            }
    summary["per_model_fold_metrics"] = full_metric_summary
    # nested-selected vs AgeBMI_LR / AgeOnly_LR (ghép cặp theo fold)
    selected_auc = fdf.sort_values(["repeat", "outer_fold"])["roc_auc"].values
    adf_sorted = adf.sort_values(["repeat", "outer_fold"])
    vs_base = []
    for b in ["AgeOnly_LR", "AgeBMI_LR", "Majority"]:
        col = f"auc_{b}"
        if col in adf_sorted:
            d = selected_auc - adf_sorted[col].values
            vs_base.append({"model_a": "nested_selected", "model_b": b, "metric": "roc_auc",
                            **nadeau_bengio_ttest(d, n_train, n_test)})
    adj = holm_adjust([c["p_value"] for c in vs_base]) if vs_base else []
    for c, a in zip(vs_base, adj):
        c["p_value_holm"] = a
    summary["nested_selected_vs_simple_baselines"] = vs_base
    summary["cardinality_check"] = {"fold_estimates_expected": n_ok * k, "fold_estimates_found": int(len(fdf))}
    # ---- bảng kết quả dạng phẳng ----
    pdf.to_csv(os.path.join(out_dir, "results_pooled_by_repeat.csv"), index=False)
    fdf.to_csv(os.path.join(out_dir, "results_by_fold.csv"), index=False)
    _dump(out_dir, summary)
    return summary


def _dump(out_dir, summary):
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", required=True, choices=list(DISEASE_CONFIGS))
    ap.add_argument("--mode", default="quick", choices=list(MODES))
    ap.add_argument("--track", default="full", choices=["full", "screening"])
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--cleaning-policy", default="legacy_v2", choices=["legacy_v2", "strict_v3"],
                    help="legacy_v2 tái lập artifact cũ; strict_v3 dùng quy tắc dữ liệu đã hiệu chỉnh")
    ap.add_argument("--grouping-strategy", default="none", choices=["none", "exact_feature_vector", "participant_id"],
                    help="Sensitivity: exact feature profile hoặc participant ID nếu nguồn có ID đáng tin cậy.")
    ap.add_argument("--ignore-overrides", action="store_true",
                    help="Bỏ RESEARCH_OVERRIDES (Hypertension: dùng đủ 5 mô hình x 5 repeats như profile research chuẩn).")
    a = ap.parse_args()
    s = run_repeated_nested_cv(a.disease, a.mode, a.track, a.repeats, resume=not a.no_resume,
                               cleaning_policy=a.cleaning_policy, grouping_strategy=a.grouping_strategy,
                               ignore_overrides=a.ignore_overrides,
                               log=lambda m: print(m, flush=True))
    nm = s.get("nested_selected_model_metrics", {}).get("roc_auc")
    print(f"[{a.disease}/{a.track}/{a.mode}/{a.cleaning_policy}] status={s['status']} repeats={s['repeats_completed']}/{s['repeats_planned']}")
    if nm:
        print(f"  ROC-AUC fold-level mean={nm['fold_level_mean']:.4f} corrected 95% CI=({nm['corrected_ci_lower']:.4f}, {nm['corrected_ci_upper']:.4f})")
