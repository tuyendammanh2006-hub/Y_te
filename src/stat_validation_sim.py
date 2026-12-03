"""
stat_validation_sim.py
======================
Mô phỏng Monte Carlo kiểm chứng độ bao phủ thực tế (empirical coverage) của:
  1) CI t-interval ngây thơ: mean ± t_{J-1} * sqrt(s^2 / J)
  2) CI hiệu chỉnh Nadeau–Bengio (2003): mean ± t_{J-1} * sqrt((1/J + n_test/n_train) * s^2)

Chạy trên dữ liệu tổng hợp có ground truth (biết mô hình sinh dữ liệu):
  - Ước lượng "true expected CV AUC" (kỳ vọng AUC của quy trình huấn luyện trên cỡ mẫu n_train)
    bằng Monte Carlo độc lập lớn (M_ref=400 tập huấn luyện độc lập, đánh giá trên tập test lớn N_pop=30,000).
  - Sau đó sinh N_sim tập dữ liệu độc lập cỡ n, chạy Repeated Stratified K-Fold CV (k=5, repeats=5, J=25),
    tính tỉ lệ CI chứa giá trị kỳ vọng thật (so với mức danh nghĩa 95%).

Chạy: python src/stat_validation_sim.py
"""
import os
import sys
import json
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORTS_DIR
from stat_tests import corrected_mean_ci

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "stat_validation")


def _naive_ci(values, alpha=0.05):
    v = np.asarray(values, dtype=float)
    J = len(v)
    se = float(np.sqrt(v.var(ddof=1) / J))
    tc = stats.t.ppf(1 - alpha / 2, df=J - 1)
    m = float(v.mean())
    return m - tc * se, m + tc * se


def _generate_logistic_data(n, beta, rng):
    p = len(beta)
    X = rng.randn(n, p)
    logits = X @ beta
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.rand(n) < probs).astype(int)
    # Bảo đảm đủ cả 2 lớp
    if y.sum() < 10 or (n - y.sum()) < 10:
        y[:10] = 0
        y[10:20] = 1
    return X, y


def estimate_true_expected_auc(n_train, beta, n_mc=400, n_pop=30000, seed=9999):
    """Ước lượng kỳ vọng AUC của quy trình LogisticRegression(n_train) trên phân phối quần thể thật."""
    rng = np.random.RandomState(seed)
    X_pop, y_pop = _generate_logistic_data(n_pop, beta, rng)
    aucs = []
    for _ in range(n_mc):
        Xtr, ytr = _generate_logistic_data(n_train, beta, rng)
        mdl = LogisticRegression(max_iter=300).fit(Xtr, ytr)
        aucs.append(roc_auc_score(y_pop, mdl.predict_proba(X_pop)[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1) / np.sqrt(n_mc))


def simulate_nb_coverage(n=600, k=5, repeats=5, n_sim=200, alpha=0.05, seed=20261128):
    """Chạy mô phỏng coverage cho CI ngây thơ vs Nadeau–Bengio."""
    rng = np.random.RandomState(seed)
    beta = np.array([0.8, -0.6, 0.5, 0.3, -0.2])
    n_train_fold = int(round(n * (k - 1) / k))
    true_auc, mc_se = estimate_true_expected_auc(n_train_fold, beta, seed=seed + 1)

    naive_hits, nb_hits = 0, 0
    naive_widths, nb_widths = [], []
    means = []

    for s in range(n_sim):
        X, y = _generate_logistic_data(n, beta, rng)
        fold_aucs = []
        n_tr_list, n_te_list = [], []
        for r in range(repeats):
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + 1000 * s + r)
            for tr, te in skf.split(X, y):
                mdl = LogisticRegression(max_iter=300).fit(X[tr], y[tr])
                fold_aucs.append(roc_auc_score(y[te], mdl.predict_proba(X[te])[:, 1]))
                n_tr_list.append(len(tr))
                n_te_list.append(len(te))
        means.append(float(np.mean(fold_aucs)))
        nlo, nhi = _naive_ci(fold_aucs, alpha=alpha)
        nb = corrected_mean_ci(fold_aucs, float(np.mean(n_tr_list)), float(np.mean(n_te_list)), alpha=alpha)
        naive_hits += int(nlo <= true_auc <= nhi)
        nb_hits += int(nb["ci_lower"] <= true_auc <= nb["ci_upper"])
        naive_widths.append(nhi - nlo)
        nb_widths.append(nb["ci_upper"] - nb["ci_lower"])

    return {
        "n": n, "k_folds": k, "repeats": repeats, "J": k * repeats, "n_sim": n_sim,
        "nominal_coverage": 1.0 - alpha,
        "true_expected_auc": true_auc, "true_auc_mc_se": mc_se,
        "mean_cv_auc_across_sims": float(np.mean(means)),
        "naive_ci": {
            "empirical_coverage": float(naive_hits / n_sim),
            "mean_width": float(np.mean(naive_widths)),
        },
        "nadeau_bengio_ci": {
            "empirical_coverage": float(nb_hits / n_sim),
            "mean_width": float(np.mean(nb_widths)),
        },
    }


def run(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    configs = [
        {"n": 500, "k": 5, "repeats": 5, "n_sim": 200, "seed": 20261128},
        {"n": 1500, "k": 5, "repeats": 5, "n_sim": 200, "seed": 20261129},
    ]
    results = []
    for cfg in configs:
        log(f"[stat_sim] n={cfg['n']}, k={cfg['k']}, repeats={cfg['repeats']}, n_sim={cfg['n_sim']}")
        res = simulate_nb_coverage(**cfg)
        log(f"  true_auc={res['true_expected_auc']:.4f} | naive cov={res['naive_ci']['empirical_coverage']:.3f} "
            f"(w={res['naive_ci']['mean_width']:.4f}) | NB cov={res['nadeau_bengio_ci']['empirical_coverage']:.3f} "
            f"(w={res['nadeau_bengio_ci']['mean_width']:.4f})")
        results.append(res)
    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Monte Carlo simulation of empirical coverage for naive vs Nadeau-Bengio corrected t-intervals (nominal 95%)",
        "simulations": results,
    }
    with open(os.path.join(out_dir, "nb_ci_coverage_sim.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return payload


if __name__ == "__main__":
    run(log=lambda m: print(m, flush=True))
