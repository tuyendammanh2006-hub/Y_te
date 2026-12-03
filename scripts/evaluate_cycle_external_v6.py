#!/usr/bin/env python3
"""Cycle-held-out (temporal/sample-independent) validation on the CDC NHANES 2009-2012 extract.

THIẾT KẾ (khai báo trước, không dùng dữ liệu đích để chọn/huấn luyện):
  * Hai hướng: phát triển 2009-2010 -> kiểm định 2011-2012, và ngược lại.
  * Chọn thuật toán CHỈ bằng 3-fold CV bên trong cohort phát triển (AUC trung bình); mọi 5 mô hình
    + 3 baseline đều được báo cáo trên cohort đích, mô hình được chọn chỉ đánh dấu.
  * Hiệu chuẩn: (a) as-is; (b) hiệu chuẩn lại logistic (slope+intercept) và (c) intercept-only, được fit
    trên một nửa cohort đích rồi đánh giá trên nửa còn lại, lặp N lần chia ngẫu nhiên phân tầng.
  * Công bằng: TPR/FPR/PPV/Brier/AUC theo giới, chủng tộc/dân tộc (RIDRETH1) và nhóm tuổi, tại ngưỡng 0.5 và
    ngưỡng Youden suy ra từ OOF của cohort phát triển (không dùng cohort đích).
  * Trọng số WTMEC2YR (trọng số của từng chu kỳ) chỉ dùng cho AUC/prevalence mô tả; KHÔNG phải CI theo thiết kế khảo sát.

GIỚI HẠN: hai chu kỳ thuộc cùng chương trình NHANES/khung mẫu của NCHS nên đây là validation theo thời gian/mẫu
khác người tham gia, KHÔNG phải cohort lâm sàng độc lập về cơ sở, quy trình đo hay quần thể.
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from config import MODEL_ZOO
import repeated_nested_cv as rn
from eval_metrics import full_metric_set
from evaluate_locked_test_v5 import (wilson, bootstrap_metric_ci, subgroup_report, build_subgroups,
                                     _fast_calibration_params)

DISEASE = "hypertension_nhanes_cdc"
CYCLES = ["2009-2010", "2011-2012"]
SEED = 20261129


def _fit_intercept_only(y, p):
    z = logit(np.clip(p, 1e-7, 1 - 1e-7)); a = 0.0
    for _ in range(50):
        mu = expit(z + a); g = np.sum(y - mu); h = max(np.sum(mu * (1 - mu)), 1e-9)
        step = g / h; a += step
        if abs(step) < 1e-9: break
    return float(a)


def _recal(p, slope=1.0, intercept=0.0):
    return expit(intercept + slope * logit(np.clip(p, 1e-7, 1 - 1e-7)))


def _paired_boot_delta_auc(y, pa, pb, reps=500, seed=SEED):
    rng = np.random.default_rng(seed); i0 = np.where(y == 0)[0]; i1 = np.where(y == 1)[0]; d = []
    for _ in range(reps):
        ix = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        d.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
    return float(np.mean(d)), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def _youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); k = int(np.argmax(tpr - fpr)); return float(thr[k])


def _fair_gaps(frame, y, p, thr, label):
    rows = []; y = np.asarray(y).astype(int); pred = (np.asarray(p) >= thr).astype(int)
    for gname, series in build_subgroups(frame).items():
        s = series.reset_index(drop=True); per = []
        for val in sorted(s.unique()):
            ix = np.where(s.values == val)[0]; yy, pr = y[ix], pred[ix]
            ev, neg = int(yy.sum()), int((1 - yy).sum())
            tp = int(((pr == 1) & (yy == 1)).sum()); fp = int(((pr == 1) & (yy == 0)).sum())
            ok = len(ix) >= 50 and ev >= 10 and neg >= 10
            per.append({"group_variable": gname, "group": str(val), "threshold_rule": label, "threshold": thr,
                        "n": len(ix), "events": ev, "TPR": tp / ev if ev else None, "TPR_ci95_wilson": wilson(tp, ev),
                        "FPR": fp / neg if neg else None, "FPR_ci95_wilson": wilson(fp, neg),
                        "estimable": ok})
        ok_rows = [r for r in per if r["estimable"]]
        for r in per:
            r["gap_TPR_max_minus_min_in_variable"] = (max(x["TPR"] for x in ok_rows) - min(x["TPR"] for x in ok_rows)) if len(ok_rows) > 1 else None
            r["gap_FPR_max_minus_min_in_variable"] = (max(x["FPR"] for x in ok_rows) - min(x["FPR"] for x in ok_rows)) if len(ok_rows) > 1 else None
        rows += per
    return rows


def run_direction(track, dev_c, ext_c, out_dir, n_recal=50, boot=500):
    X, y, build, df = rn._load_xy(DISEASE, track, "strict_v3", return_frame=True)
    cyc = df["Cycle"].astype(str).values; w = df["WTMEC2YR"].astype(float).values
    d_ix = np.where(cyc == dev_c)[0]; e_ix = np.where(cyc == ext_c)[0]
    Xd, yd, Xe, ye, we = X.iloc[d_ix], y[d_ix], X.iloc[e_ix].reset_index(drop=True), y[e_ix], w[e_ix]
    # ---- chọn mô hình: inner CV chỉ trên cohort phát triển ----
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
    oof = {m: np.zeros(len(yd)) for m in MODEL_ZOO}; fold_auc = {m: [] for m in MODEL_ZOO}
    for tr, va in skf.split(Xd, yd):
        pp = build(); A = rn._to_dense(pp.fit_transform(Xd.iloc[tr])); B = rn._to_dense(pp.transform(Xd.iloc[va]))
        for m in MODEL_ZOO:
            pr = rn._make_model(m).fit(A, yd[tr]).predict_proba(B)[:, 1]; oof[m][va] = pr
            fold_auc[m].append(roc_auc_score(yd[va], pr))
    inner = {m: float(np.mean(v)) for m, v in fold_auc.items()}; selected = max(inner, key=inner.get)
    thr_dev = _youden(yd, oof[selected])
    # ---- huấn luyện lại trên toàn bộ cohort phát triển, dự đoán cohort đích ----
    pp = build(); A = rn._to_dense(pp.fit_transform(Xd)); B = rn._to_dense(pp.transform(Xe))
    probs = {m: rn._make_model(m).fit(A, yd).predict_proba(B)[:, 1] for m in MODEL_ZOO}
    for b in rn.BASELINES:
        p = rn._fit_baseline(b, DISEASE, Xd, yd, Xe)
        if p is not None: probs[b] = p
    tag = f"{track}_dev{dev_c}_ext{ext_c}"
    res = {"track": track, "development_cycle": dev_c, "external_cycle": ext_c, "n_dev": int(len(yd)), "events_dev": int(yd.sum()),
           "n_ext": int(len(ye)), "events_ext": int(ye.sum()), "prevalence_dev": float(yd.mean()), "prevalence_ext": float(ye.mean()),
           "weighted_prevalence_ext_WTMEC2YR": float(np.average(ye, weights=we)),
           "selected_model_by_inner_cv_on_dev": selected, "inner_cv_auc_dev": inner, "youden_threshold_from_dev_oof": thr_dev,
           "models": {}}
    for m, p in probs.items():
        ms = full_metric_set(ye, p)
        res["models"][m] = {**ms, "roc_auc_ci95_bootstrap": bootstrap_metric_ci(ye, p, "roc_auc", SEED, boot),
                            "average_precision_ci95_bootstrap": bootstrap_metric_ci(ye, p, "average_precision", SEED + 1, boot),
                            "brier_ci95_bootstrap": bootstrap_metric_ci(ye, p, "brier", SEED + 2, boot),
                            "weighted_roc_auc_WTMEC2YR_descriptive": float(roc_auc_score(ye, p, sample_weight=we)),
                            "is_selected": m == selected}
    if "AgeBMI_LR" in probs:
        d, ci = _paired_boot_delta_auc(ye, probs[selected], probs["AgeBMI_LR"], boot)
        res["selected_minus_AgeBMI_LR_auc"] = {"mean_paired_bootstrap_delta": d, "ci95": ci}
    # ---- hiệu chuẩn: fit trên nửa đích, đánh giá nửa còn lại ----
    ps = probs[selected]; rng = np.random.default_rng(SEED); rows = []
    for r in range(n_recal):
        idx = np.arange(len(ye)); cal = np.zeros(len(ye), bool)
        for c in (0, 1):
            ii = rng.permutation(np.where(ye == c)[0]); cal[ii[: len(ii) // 2]] = True
        ev = ~cal
        s, a = _fast_calibration_params(ye[cal], ps[cal]); a0 = _fit_intercept_only(ye[cal], ps[cal])
        for name, pe in [("as_is", ps[ev]), ("recal_intercept_only", _recal(ps[ev], 1.0, a0)),
                         ("recal_slope_intercept", _recal(ps[ev], s, a))]:
            m = full_metric_set(ye[ev], pe)
            rows.append({"split": r, "method": name, "brier": m["brier"], "ece": m["ece"],
                         "calibration_slope": m["calibration_slope"], "calibration_in_the_large": m["calibration_in_the_large"]})
    cal_df = pd.DataFrame(rows)
    summ = cal_df.groupby("method").agg(["mean", "std"]).round(5); summ.columns = ["_".join(c) for c in summ.columns]
    res["calibration_protocol"] = {"n_random_half_splits": n_recal, "summary_by_method": summ.reset_index().to_dict("records"),
                                   "note": "Recalibration parameters fit on one stratified half of the external cycle and evaluated on the other half; "
                                           "split-to-split SD reflects split variability, not a population CI."}
    cal_df.to_csv(out_dir / f"{tag}_recalibration_splits.csv", index=False)
    # ---- công bằng ----
    pe_sel = probs[selected]
    fair_detail = []
    for name, series in build_subgroups(Xe).items():
        g = pd.DataFrame({name: series.reset_index(drop=True)})
        fair_detail += subgroup_report(g, ye, pe_sel, name, seed=42)
    pd.DataFrame(fair_detail).to_csv(out_dir / f"{tag}_fairness_detail_thr0.5.csv", index=False)
    gaps = _fair_gaps(Xe, ye, pe_sel, 0.5, "fixed_0.5") + _fair_gaps(Xe, ye, pe_sel, thr_dev, "youden_from_dev_oof")
    pd.DataFrame(gaps).to_csv(out_dir / f"{tag}_fairness_gaps.csv", index=False)
    pd.DataFrame({"y_true": ye, "weight_WTMEC2YR": we, **{f"p_{m}": p for m, p in probs.items()}}).to_csv(
        out_dir / f"{tag}_external_predictions.csv", index=False)
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", default=str(ROOT / "reports/revision_v6_execution/cycle_external"))
    ap.add_argument("--recal-splits", type=int, default=50); ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); all_res = []
    for track in ["full", "screening"]:
        for dev_c, ext_c in [(CYCLES[0], CYCLES[1]), (CYCLES[1], CYCLES[0])]:
            t = time.time(); r = run_direction(track, dev_c, ext_c, out, a.recal_splits, a.boot); all_res.append(r)
            sel = r["selected_model_by_inner_cv_on_dev"]
            print(f"[{track}] {dev_c}->{ext_c}: chọn {sel}; AUC ngoại kiểm={r['models'][sel]['roc_auc']:.4f} "
                  f"(AgeBMI_LR={r['models'].get('AgeBMI_LR', {}).get('roc_auc', float('nan')):.4f}) [{time.time()-t:.0f}s]", flush=True)
    rows = []
    for r in all_res:
        for m, v in r["models"].items():
            rows.append({"track": r["track"], "dev": r["development_cycle"], "ext": r["external_cycle"], "model": m,
                         "selected": v["is_selected"], "roc_auc": v["roc_auc"], "auc_ci_lo": (v["roc_auc_ci95_bootstrap"] or [None, None])[0],
                         "auc_ci_hi": (v["roc_auc_ci95_bootstrap"] or [None, None])[1], "average_precision": v["average_precision"],
                         "brier": v["brier"], "ece": v["ece"], "calibration_slope": v["calibration_slope"],
                         "calibration_in_the_large": v["calibration_in_the_large"]})
    pd.DataFrame(rows).to_csv(out / "CYCLE_EXTERNAL_SUMMARY.csv", index=False)
    (out / "CYCLE_EXTERNAL_ALL.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
