"""
results_loader.py — SINGLE SOURCE OF TRUTH (revision V2, Phase 9)
================================================================
Gom kết quả từ các artifact thực nghiệm vào reports/results/*.json. Mọi báo cáo Markdown PHẢI lấy số từ đây
(report_generator.py); không gõ tay số liệu vào nhiều file.

Mỗi bản ghi kết quả có: result_id, category, dataset_id, model_id, track, experiment_id, seed, split_strategy,
metric, estimate, ci_lower, ci_upper, ci_method, source_artifact, source_sha256, timestamp_utc, mode, status.

category:
  current_official : kết quả hiện hành của đợt revision V2 (cấu hình RESEARCH đã hoàn thành đủ repeats).
  historical       : kết quả của các phiên bản trước (nested CV 1 lần, số liệu OOF cũ) — giữ nguyên, không xóa.
  exploratory      : kết quả mô tả, không dùng làm bằng chứng xác nhận (OOF DeLong/McNemar cũ, bootstrap có điều kiện...).
  rejected         : diễn giải/kết quả bị bác bỏ ở revision V2 (kèm lý do).
  quick_mode       : kết quả chạy QUICK — chỉ kiểm thử chức năng, KHÔNG BAO GIỜ trong bảng chính thức.
status: CURRENT | STALE (artifact nguồn đã đổi/mất so với hash lúc sinh) — kiểm bởi validation.py.
"""
import os
import sys
import json
import time
import glob
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from config import DISEASE_CONFIGS, MODELS_DIR, REPORTS_DIR

RESULTS_DIR = os.path.join(REPORTS_DIR, "results")
EXP = os.path.join(REPORTS_DIR, "experiments")
DATASETS = ["cardio", "diabetes", "hypertension", "hypertension_nhanes"]
REQUIRED_FIELDS = ["result_id", "category", "dataset_id", "model_id", "track", "experiment_id", "seed", "split_strategy",
                   "metric", "estimate", "ci_lower", "ci_upper", "ci_method", "source_artifact", "source_sha256",
                   "timestamp_utc", "mode", "status"]
CATEGORIES = {"current_official", "historical", "exploratory", "rejected", "quick_mode"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mtime_iso(path):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(path)))


class Recorder:
    def __init__(self):
        self.records = []

    def add(self, category, dataset_id, metric, estimate, source, *, model_id=None, track="full", experiment_id="",
            seed=None, split_strategy="", ci=(None, None), ci_method=None, mode="research", timestamp=None, note=None):
        r = {"result_id": f"{category}:{dataset_id}:{track}:{experiment_id}:{model_id}:{metric}",
             "category": category, "dataset_id": dataset_id, "model_id": model_id, "track": track,
             "experiment_id": experiment_id, "seed": seed, "split_strategy": split_strategy, "metric": metric,
             "estimate": None if estimate is None else float(estimate),
             "ci_lower": None if ci[0] is None else float(ci[0]), "ci_upper": None if ci[1] is None else float(ci[1]),
             "ci_method": ci_method, "source_artifact": rel(source), "source_sha256": sha256(source),
             "timestamp_utc": timestamp or mtime_iso(source), "mode": mode, "status": "CURRENT"}
        if note:
            r["note"] = note
        self.records.append(r)


def collect_model_metrics(rec, sources):
    # ---- historical: nested CV 1 lần (số liệu của các bản trước) ----
    for d in DATASETS:
        for track, fn in [("full", f"{d}_best_model_metadata.json"), ("screening", f"{d}_screening_best_model_metadata.json")]:
            p = os.path.join(MODELS_DIR, fn)
            if not os.path.exists(p):
                continue
            sources.add(p)
            m = _load(p)
            op, nm = m["official_performance"], m["nested_metrics"]
            kw = dict(model_id=m["best_model_name"], track=track, experiment_id="nested_cv_single_run_v1", seed=42,
                      split_strategy="Nested Stratified 5x3 CV, pooled outer OOF (1 repeat)", mode="historical")
            rec.add("historical", d, "roc_auc_pooled_outer_oof", op["roc_auc"], p, **kw)
            rec.add("historical", d, "average_precision_pooled_outer_oof", op["average_precision"], p, **kw)
            rec.add("historical", d, "brier_pooled_outer_oof", op["brier_score"], p, **kw)
            rec.add("historical", d, "roc_auc_outer_fold_mean", nm["Outer ROC-AUC Mean"], p, **kw,
                    note=f"SD giữa 5 fold = {nm['Outer ROC-AUC Std']:.4f} (không phải CI)")
    # ---- current official / quick: repeated nested CV ----
    for mode in ("research", "quick"):
        for sp in sorted(glob.glob(os.path.join(EXP, "repeated_nested_cv", mode, "*", "summary.json"))):
            sources.add(sp)
            s = _load(sp)
            c = s["configuration"]
            tag = c["disease"] if c["track"] == "full" else f"{c['disease']}_screening"
            d, track = c["disease"], c["track"]
            official = (mode == "research" and s.get("is_official"))
            cat = "current_official" if official else ("quick_mode" if mode == "quick" else "exploratory")
            note = None if official else f"status={s['status']}, repeats {s['repeats_completed']}/{s['repeats_planned']}"
            for met, v in s.get("nested_selected_model_metrics", {}).items():
                rec.add(cat, d, met, v["fold_level_mean"], sp, model_id="nested_selected", track=track,
                        experiment_id=f"repeated_nested_cv_{mode}", seed=c["base_seed"],
                        split_strategy=f"Repeated Nested Stratified CV outer={c['outer_splits']} inner={c['inner_splits']} repeats={s['repeats_completed']}",
                        ci=(v["corrected_ci_lower"], v["corrected_ci_upper"]),
                        ci_method="t-interval, Nadeau-Bengio corrected variance", mode=mode, note=note)
            for b, v in s.get("per_model_fold_auc", {}).items():
                rec.add(cat, d, "roc_auc", v["mean_fold_auc"], sp, model_id=b, track=track,
                        experiment_id=f"repeated_nested_cv_{mode}", seed=c["base_seed"],
                        split_strategy="per-fold AUC on outer test folds (all models fit on outer-train)",
                        ci=(v["ci_lower"], v["ci_upper"]), ci_method="t-interval, Nadeau-Bengio corrected variance",
                        mode=mode, note=note)
    # ---- exploratory: bootstrap điều kiện trên OOF ----
    p = os.path.join(REPORTS_DIR, "advanced_evaluation.json")
    if os.path.exists(p):
        sources.add(p)
        a = _load(p)
        for d in DATASETS:
            b = a.get(d, {}).get("bootstrap_ci")
            if b:
                rec.add("exploratory", d, "roc_auc_conditional_oof_bootstrap", b["auc_point"], p, model_id="nested_selected",
                        experiment_id="conditional_oof_bootstrap", seed=None, split_strategy="Nested outer OOF, resample rows",
                        ci=(b["auc_ci_lower"], b["auc_ci_upper"]), ci_method="percentile bootstrap, conditional on OOF predictions",
                        mode="historical", note="Có điều kiện trên một bộ dự đoán OOF; không phải độ bất định của quy trình.")


def collect_statistical_tests(sources):
    out = {"current_official": [], "exploratory": [], "rejected_interpretations": []}
    for sp in sorted(glob.glob(os.path.join(EXP, "repeated_nested_cv", "research", "*", "summary.json"))):
        sources.add(sp)
        s = _load(sp)
        c = s["configuration"]
        cat = "current_official" if s.get("is_official") else "exploratory"
        for comp in s.get("paired_comparisons_vs_reference", []):
            out[cat].append({"dataset_id": c["disease"], "track": c["track"], "experiment_id": "repeated_nested_cv_research",
                             "source_artifact": rel(sp), "source_sha256": sha256(sp), "repeats_completed": s["repeats_completed"], **comp})
        for comp in s.get("nested_selected_vs_simple_baselines", []):
            out[cat].append({"dataset_id": c["disease"], "track": c["track"], "experiment_id": "repeated_nested_cv_research_baselines",
                             "source_artifact": rel(sp), "source_sha256": sha256(sp), "repeats_completed": s["repeats_completed"], **comp})
    p = os.path.join(REPORTS_DIR, "advanced_evaluation.json")
    if os.path.exists(p):
        sources.add(p)
        a = _load(p)
        for d in DATASETS:
            for name in ("delong", "mcnemar"):
                t = a.get(d, {}).get(name)
                if t:
                    out["exploratory"].append({"dataset_id": d, "test": name, "experiment_id": "legacy_oof_pairwise",
                                               "source_artifact": rel(p), "source_sha256": sha256(p),
                                               "best_model": t["best_model"], "second_model": t["second_model"],
                                               "p_value": t["p_value"], "evidence_level": "EXPLORATORY",
                                               "reason": "Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện"})
    out["rejected_interpretations"] = [
        {"claim": "Bootstrap CI trên OOF là độ bất định của toàn bộ quy trình huấn luyện", "reason": "CI có điều kiện trên một bộ dự đoán OOF"},
        {"claim": "p-value DeLong/McNemar trên OOF xác nhận mô hình A tốt hơn B", "reason": "Selection bias + giả định độc lập bị vi phạm"},
    ]
    return out


def collect_conformal(sources):
    out = {"current_official": [], "exploratory": [], "rejected_interpretations": []}
    for p in sorted(glob.glob(os.path.join(EXP, "split_conformal", "*_split_conformal.json"))):
        sources.add(p)
        m = _load(p)
        t = m["independent_test"]
        out["current_official"].append({
            "dataset_id": m["disease"], "track": m["track"], "tag": m["tag"], "experiment_id": "split_conformal_v2",
            "source_artifact": rel(p), "source_sha256": sha256(p), "timestamp_utc": m["timestamp_utc"],
            "method": m["method"], "algorithm": m["algorithm"], "split_seed": m["split_seed"],
            "split_strategy": f"stratified {m['n_train']}/{m['n_calibration']}/{m['n_test']} train/calibration/test",
            "alpha": m["alpha"], "target_coverage": m["target_coverage"], "q_hat": m["q_hat"],
            "calibration_coverage": m["calibration_coverage"], "independent_test_coverage": t["coverage"],
            "independent_test_coverage_ci95": t["coverage_clopper_pearson_95"], "n_test": t["n"],
            "mean_set_size": t["mean_set_size"], "frac_singleton": t["frac_singleton"], "frac_uncertain": t["frac_uncertain"],
            "frac_empty": t["frac_empty"], "coverage_class_positive": t["coverage_class_positive"],
            "coverage_class_negative": t["coverage_class_negative"],
            "mondrian": m.get("mondrian"),
            "repeated_splits": m["repeated_random_splits"], "exchangeability_checks": m["exchangeability_checks"],
            "limitations": m["limitations"]})
    p = os.path.join(REPORTS_DIR, "advanced_evaluation.json")
    if os.path.exists(p):
        sources.add(p)
        a = _load(p)
        for d in DATASETS:
            c = a.get(d, {}).get("conformal_prediction")
            if c:
                out["exploratory"].append({"dataset_id": d, "experiment_id": "legacy_oof_conformal_style", "source_artifact": rel(p),
                                           "source_sha256": sha256(p), "q_hat": c["q_hat"], "empirical_coverage_same_data": c["empirical_coverage"],
                                           "pct_uncertain": c["pct_uncertain"], "pct_empty": c.get("pct_empty"),
                                           "evidence_level": "EXPLORATORY: q_hat và coverage tính trên cùng dữ liệu"})
    out["rejected_interpretations"] = [{"claim": "Coverage ≈ 90% đo trên cùng OOF chứng minh đảm bảo độ phủ cho bệnh nhân mới",
                                        "reason": "Không độc lập; q_hat từ chính các score đó"}]
    return out


def _collect_dir(subdir, pattern, key):
    out = {}
    for p in sorted(glob.glob(os.path.join(EXP, subdir, pattern))):
        d = os.path.basename(p).split(f"_{key}")[0]
        out[d] = {"source_artifact": rel(p), "source_sha256": sha256(p), "data": _load(p)}
    return out


def build_all(out_dir=None, log=print):
    out_dir = out_dir or RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    sources = set()
    rec = Recorder()
    collect_model_metrics(rec, sources)
    stats = collect_statistical_tests(sources)
    conf = collect_conformal(sources)
    fair = _collect_dir("fairness_extended", "*_fairness_extended.json", "fairness_extended")
    rob = _collect_dir("robustness_extended", "*_robustness_extended.json", "robustness_extended")
    cal = _collect_dir("calibration_extended", "*_calibration_extended.json", "calibration_extended")
    for grp in (fair, rob, cal):
        for v in grp.values():
            sources.add(os.path.join(ROOT, v["source_artifact"]))
    quality = {"data_quality_report": None, "label_validity_extended": _collect_dir("label_validity", "*_label_validity_extended.json", "label_validity_extended"),
               "label_noise_experiment": None, "health_score_sensitivity": None, "provenance_registry": None}
    p = os.path.join(REPORTS_DIR, "data_quality_report.json")
    if os.path.exists(p):
        quality["data_quality_report"] = {"source_artifact": rel(p), "source_sha256": sha256(p), "data": _load(p)}
        sources.add(p)
    for key, path in [("label_noise_experiment", os.path.join(EXP, "label_noise_experiment", "summary.json")),
                      ("health_score_sensitivity", os.path.join(EXP, "health_score_sensitivity", "summary.json")),
                      ("provenance_registry", os.path.join(ROOT, "data", "raw", "provenance_registry.json"))]:
        if os.path.exists(path):
            quality[key] = {"source_artifact": rel(path), "source_sha256": sha256(path), "data": _load(path)}
            sources.add(path)
    for v in quality["label_validity_extended"].values():
        sources.add(os.path.join(ROOT, v["source_artifact"]))

    gen = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest = {"generated_at_utc": gen, "experiments": [], "source_artifacts": {rel(s): sha256(s) for s in sorted(sources)}}
    for mode in ("research", "quick"):
        for sp in sorted(glob.glob(os.path.join(EXP, "repeated_nested_cv", mode, "*", "summary.json"))):
            s = _load(sp); c = s["configuration"]
            manifest["experiments"].append({"experiment_id": f"repeated_nested_cv_{mode}", "dataset_id": c["disease"], "track": c["track"],
                                            "mode": mode, "status": s["status"], "repeats_completed": s["repeats_completed"],
                                            "repeats_planned": s["repeats_planned"], "config_hash": c["config_hash"],
                                            "models": c["models"], "environment": c["environment"], "official": bool(s.get("is_official")),
                                            "artifact_dir": rel(os.path.dirname(sp))})
    for p in sorted(glob.glob(os.path.join(EXP, "split_conformal", "*_split_conformal.json"))):
        m = _load(p)
        manifest["experiments"].append({"experiment_id": "split_conformal_v2", "dataset_id": m["disease"], "track": m["track"], "mode": "research",
                                        "status": "COMPLETE", "split_seed": m["split_seed"], "algorithm": m["algorithm"], "official": True,
                                        "artifact_dir": rel(os.path.dirname(p))})
    p = os.path.join(EXP, "label_noise_experiment", "configuration.json")
    if os.path.exists(p):
        c = _load(p)
        manifest["experiments"].append({"experiment_id": "label_noise_experiment", "datasets": c["datasets"], "mode": "research", "status": "COMPLETE",
                                        "seeds_detector": c["n_seeds_detector"], "base_seed": c["base_seed"], "official": True,
                                        "artifact_dir": rel(os.path.dirname(p))})
    tr = os.path.join(REPORTS_DIR, "revision_v2", "final_test_results.json")
    manifest["final_test_run"] = _load(tr) if os.path.exists(tr) else {"status": "NOT RUN"}
    if os.path.exists(tr):
        manifest["source_artifacts"][rel(tr)] = sha256(tr)

    cats = {}
    for r in rec.records:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    docs = {
        "model_metrics.json": {"generated_at_utc": gen, "records": rec.records},
        "statistical_tests.json": {"generated_at_utc": gen, **stats},
        "conformal_results.json": {"generated_at_utc": gen, **conf},
        "fairness_results.json": {"generated_at_utc": gen, "datasets": fair},
        "robustness_results.json": {"generated_at_utc": gen, "datasets": rob, "calibration": cal},
        "dataset_quality_results.json": {"generated_at_utc": gen, **quality},
        "experiment_manifest.json": manifest,
    }
    docs["results_summary.json"] = {
        "generated_at_utc": gen,
        "note": "Single source of truth. Báo cáo Markdown phải sinh từ các file trong thư mục này.",
        "files": [k for k in docs], "record_counts_by_category": cats,
        "current_official_available": cats.get("current_official", 0) > 0,
        "datasets": DATASETS,
        "status_legend": {"CURRENT": "hash nguồn khớp", "STALE": "nguồn đã đổi/mất (xem validation_report.json)"},
    }
    for name, d in docs.items():
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1, default=float)
    log(f"wrote {len(docs)} files to {rel(out_dir)}; records: {cats}")
    return docs


def load_central(out_dir=None):
    out_dir = out_dir or RESULTS_DIR
    need = ["results_summary.json", "model_metrics.json", "statistical_tests.json", "conformal_results.json",
            "fairness_results.json", "robustness_results.json", "dataset_quality_results.json", "experiment_manifest.json"]
    missing = [n for n in need if not os.path.exists(os.path.join(out_dir, n))]
    if missing:
        raise FileNotFoundError(f"Thiếu file kết quả trung tâm: {missing}. Chạy: python src/reporting/results_loader.py")
    return {n[:-5]: _load(os.path.join(out_dir, n)) for n in need}


if __name__ == "__main__":
    build_all()
