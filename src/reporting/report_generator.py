"""
report_generator.py — sinh bảng/báo cáo Markdown TỪ reports/results/*.json (revision V2, Phase 9/11).
Không có số liệu gõ tay: mọi con số lấy từ results_loader.load_central().
  - reports/results/results_tables.md
  - reports/STATISTICAL_VALIDATION.md
  - khối "AUTO-GENERATED" (idempotent) chèn vào README, final_report, project_evaluation, DEFENSE_READINESS,
    VERIFICATION_STATUS và model cards (số cũ phía dưới được ghi rõ là HISTORICAL).
"""
import os
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reporting.results_loader import ROOT, RESULTS_DIR, load_central, DATASETS

BEGIN = "<!-- BEGIN AUTO-GENERATED:revision_v2 (không sửa tay; sinh bởi src/reporting/report_generator.py) -->"
END = "<!-- END AUTO-GENERATED:revision_v2 -->"
NC = "NOT COMPLETED"


def f4(x):
    return NC if x is None else f"{x:.4f}"


def ci(lo, hi):
    return "—" if lo is None or hi is None else f"[{lo:.4f}, {hi:.4f}]"


def _recs(central, category, metric=None, model_id=None, dataset=None, track=None):
    out = []
    for r in central["model_metrics"]["records"]:
        if r["category"] != category:
            continue
        if metric and r["metric"] != metric:
            continue
        if model_id and r["model_id"] != model_id:
            continue
        if dataset and r["dataset_id"] != dataset:
            continue
        if track and r["track"] != track:
            continue
        out.append(r)
    return out


def table_current_official(c):
    rows = ["| Dataset | Track | ROC-AUC [CI 95% hiệu chỉnh] | Avg Precision | Brier | Log Loss | F1 | Sens | Spec | ECE | Cal. slope | Repeats |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    exps = {(e["dataset_id"], e["track"]): e for e in c["experiment_manifest"]["experiments"]
            if e["experiment_id"] == "repeated_nested_cv_research"}
    for d in DATASETS:
        for track in ("full", "screening"):
            e = exps.get((d, track))
            if e is None:
                if track == "full":
                    rows.append(f"| {d} | {track} | {NC} | | | | | | | | | 0 |")
                continue
            rr = {r["metric"]: r for r in _recs(c, "current_official", dataset=d, track=track, model_id="nested_selected")}
            if not rr:
                rows.append(f"| {d} | {track} | {NC} ({e['status']}, {e['repeats_completed']}/{e['repeats_planned']} repeats) | | | | | | | | | {e['repeats_completed']}/{e['repeats_planned']} |")
                continue
            g = lambda k: f4(rr[k]["estimate"]) if k in rr else "—"
            a = rr["roc_auc"]
            rows.append(f"| {d} | {track} | {a['estimate']:.4f} {ci(a['ci_lower'], a['ci_upper'])} | {g('average_precision')} | {g('brier')} | {g('log_loss')} | {g('f1')} | {g('sensitivity')} | {g('specificity')} | {g('ece')} | {g('calibration_slope')} | {e['repeats_completed']}/{e['repeats_planned']} |")
    return "\n".join(rows)


def table_models_baselines(c):
    rows = ["| Dataset | Track | Mô hình | AUC theo fold (mean) | CI 95% hiệu chỉnh |", "|---|---|---|---|---|"]
    for r in _recs(c, "current_official", metric="roc_auc"):
        if r["model_id"] == "nested_selected":
            continue
        rows.append(f"| {r['dataset_id']} | {r['track']} | {r['model_id']} | {r['estimate']:.4f} | {ci(r['ci_lower'], r['ci_upper'])} |")
    return "\n".join(rows) if len(rows) > 2 else NC


def table_paired(c):
    rows = ["| Dataset | Track | A vs B | ΔAUC (A−B) | CI 95% hiệu chỉnh | Cohen dz | p (NB) | p (Holm) | Kết luận |", "|---|---|---|---|---|---|---|---|---|"]
    for t in c["statistical_tests"]["current_official"]:
        rows.append(f"| {t['dataset_id']} | {t['track']} | {t['model_a']} vs {t['model_b']} | {t['mean_diff']:+.4f} | {ci(t['ci_lower'], t['ci_upper'])} | "
                    f"{t['cohens_dz']:.2f} | {t['p_value']:.4g} | {t.get('p_value_holm', float('nan')):.4g} | {t.get('conclusion', '')} |")
    return "\n".join(rows) if len(rows) > 2 else NC


def table_conformal(c):
    rows = ["| Tag | Thuật toán | Target | q_hat | Calibration cov. | Independent-test cov. [CP 95%] | n_test | Mean set size | Singleton | Uncertain {0,1} | Empty {} | Cov. lớp dương | Cov. lớp âm |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in c["conformal_results"]["current_official"]:
        rows.append(f"| {t['tag']} | {t['algorithm']} | {t['target_coverage']:.2f} | {t['q_hat']:.4f} | {t['calibration_coverage']:.4f} | "
                    f"{t['independent_test_coverage']:.4f} {ci(*t['independent_test_coverage_ci95'])} | {t['n_test']:,} | {t['mean_set_size']:.3f} | "
                    f"{t['frac_singleton']:.3f} | {t['frac_uncertain']:.3f} | {t['frac_empty']:.3f} | {t['coverage_class_positive']:.3f} | {t['coverage_class_negative']:.3f} |")
    return "\n".join(rows) if len(rows) > 2 else NC


def table_historical(c):
    rows = ["| Dataset | Track | Mô hình được chọn | ROC-AUC pooled (nested, 1 repeat) | AP | Brier | AUC outer-fold mean |", "|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        for track in ("full", "screening"):
            a = _recs(c, "historical", "roc_auc_pooled_outer_oof", dataset=d, track=track)
            if not a:
                continue
            ap = _recs(c, "historical", "average_precision_pooled_outer_oof", dataset=d, track=track)[0]
            br = _recs(c, "historical", "brier_pooled_outer_oof", dataset=d, track=track)[0]
            fm = _recs(c, "historical", "roc_auc_outer_fold_mean", dataset=d, track=track)[0]
            rows.append(f"| {d} | {track} | {a[0]['model_id']} | {a[0]['estimate']:.4f} | {ap['estimate']:.4f} | {br['estimate']:.4f} | {fm['estimate']:.4f} |")
    return "\n".join(rows)


def table_fairness(c):
    rows = ["| Dataset | Thuộc tính | DPD | EOD | FPR diff | PPV diff | Equalized-odds gap | EOD CI95 (có điều kiện OOF) |", "|---|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        fx = c["fairness_results"]["datasets"].get(d)
        if not fx:
            continue
        for attr in ("sex", "age_group"):
            a = fx["data"].get(attr)
            if a and "gaps" in a:
                g, b = a["gaps"], a["gaps_bootstrap_ci95_conditional_on_oof"]["equal_opportunity_diff"]
                rows.append(f"| {d} | {attr} | {g['demographic_parity_diff']:.3f} | {g['equal_opportunity_diff']:.3f} | {g['fpr_diff']:.3f} | {g['ppv_diff']:.3f} | {g['equalized_odds_gap']:.3f} | [{b[0]:.2f}, {b[1]:.2f}] |")
    return "\n".join(rows)


def table_quality(c):
    q = c["dataset_quality_results"]
    rows = ["| Dataset | Health Score (heuristic) | Label Validity | Cohen d (biến định nghĩa) | AUC đơn biến (CI95) | κ với quy tắc chuẩn |", "|---|---|---|---|---|---|"]
    dq = (q.get("data_quality_report") or {}).get("data", {})
    for d in DATASETS:
        lv = q["label_validity_extended"].get(d, {}).get("data")
        sc = dq.get(d, {}).get("health_score", "—")
        st = next((k["status"] for k in dq.get(d, {}).get("checks", []) if k["check"] == "Label Validity"), "—")
        if lv:
            ds = "; ".join(f"{s['feature']}: d={s['cohens_d']:.3f}" for s in lv["defining_feature_stats"])
            au = "; ".join(f"{s['feature']}: {s['auc_raw_direction']:.3f} [{s['auc_ci95'][0]:.3f},{s['auc_ci95'][1]:.3f}]" for s in lv["defining_feature_stats"])
            kp = "; ".join(f"{k['rule'][:22]}: κ={k['cohens_kappa']:.3f}" for k in lv["label_feature_consistency"]) or "—"
        else:
            ds = au = kp = NC
        rows.append(f"| {d} | {sc} | {st} | {ds} | {au} | {kp} |")
    return "\n".join(rows)


def table_noise(c):
    n = (c["dataset_quality_results"].get("label_noise_experiment") or {}).get("data")
    if not n:
        return NC
    rows = ["| Dataset | Dạng nhiễu | ρ=0% (báo động giả) | 5% | 10% | 20% | 30% | 40% |", "|---|---|---|---|---|---|---|---|"]
    by = {}
    for r in n["dataset_level_detection"]:
        by.setdefault((r["dataset"], r["noise_type"]), {})[round(r["noise_level"], 2)] = r["ds_flag_rate"]
    for (d, t), v in sorted(by.items()):
        rows.append(f"| {d} | {t} | " + " | ".join(f"{v.get(l, float('nan')):.2f}" for l in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)) + " |")
    return "\n".join(rows)


def table_tests(c):
    t = c["experiment_manifest"].get("final_test_run", {})
    if t.get("status") == "NOT RUN" or not t:
        return "Full test suite: **NOT RUN** (chưa có reports/revision_v2/final_test_results.json)."
    return (f"- pytest: **{t['passed']} passed**, {t['failed']} failed, {t['skipped']} skipped, thời gian {t['seconds']}s\n"
            f"- Môi trường: Python {t['python']}; {t.get('platform', '')}\n- compileall: {t.get('compileall', 'n/a')}\n- Thời điểm: {t['timestamp_utc']}")


def results_tables(c):
    return f"""# Bảng kết quả (tự sinh từ reports/results/)

Sinh lúc: {c['results_summary']['generated_at_utc']}. Số lượng bản ghi theo nhóm: {c['results_summary']['record_counts_by_category']}.

## 1. Kết quả hiện hành (current_official) — Repeated Nested CV, cấu hình RESEARCH
{table_current_official(c)}

CI = t-interval cho trung bình theo (repeat, fold) với phương sai hiệu chỉnh Nadeau–Bengio. Chỉ mang tính nội bộ dataset, không phải ngoại kiểm.

## 2. AUC theo fold của từng mô hình và baseline (cùng giao thức, cùng fold)
{table_models_baselines(c)}

## 3. So sánh ghép cặp định nghĩa trước (Nadeau–Bengio + Holm trong từng dataset)
{table_paired(c)}

## 4. Split Conformal (train/calibration/test độc lập)
{table_conformal(c)}

## 5. Historical official (nested CV 1 lần — giữ nguyên, không sửa)
{table_historical(c)}

## 6. Fairness (Nested outer OOF, ngưỡng 0.5 cố định)
{table_fairness(c)}

## 7. Chất lượng dữ liệu / Label validity
{table_quality(c)}

## 8. Controlled Label Noise — tỉ lệ dataset-level detector gắn cờ (ρ=0 là báo động giả)
{table_noise(c)}

## 9. Kiểm thử
{table_tests(c)}
"""


def statistical_validation(c):
    ex = c["statistical_tests"]["exploratory"]
    rej = c["statistical_tests"]["rejected_interpretations"]
    lines = ["# STATISTICAL VALIDATION (tự sinh từ reports/results/)", "",
             "## Phương pháp",
             "- **Độ bất định của quy trình:** Repeated Nested Stratified CV; CI 95% là t-interval cho trung bình qua (repeat, fold) với phương sai hiệu chỉnh Nadeau–Bengio `(1/J + n_test/n_train)·s²`.",
             "- **So sánh mô hình:** ghép cặp theo (repeat, fold); kiểm định t hiệu chỉnh Nadeau–Bengio trên ΔAUC; Holm trong từng dataset; cặp được định nghĩa trước (mỗi mô hình phức tạp vs LogisticRegression).",
             "- **DeLong/McNemar:** chỉ phù hợp cho xác nhận trên locked test độc lập; dự án CHƯA có locked test nên các kết quả OOF cũ được giữ dưới nhãn EXPLORATORY.",
             "- **Conformal:** Split Conformal, q_hat hữu hạn mẫu, đánh giá trên test độc lập.", "",
             "## Kết quả hiện hành", table_current_official(c), "", "### So sánh ghép cặp", table_paired(c), "",
             "## Conformal", table_conformal(c), "", "## Kết quả EXPLORATORY (OOF cũ — không dùng làm bằng chứng xác nhận)", ""]
    lines += ["| Dataset | Test | Cặp | p (không hiệu chỉnh) | Lý do gắn nhãn |", "|---|---|---|---|---|"]
    for t in ex:
        if "test" in t:
            lines.append(f"| {t['dataset_id']} | {t['test']} | {t['best_model']} vs {t['second_model']} | {t['p_value']:.3g} | {t['reason']} |")
    lines += ["", "## Diễn giải bị bác bỏ ở revision V2"] + [f"- ~~{r['claim']}~~ — {r['reason']}" for r in rej]
    lines += ["", "## Giới hạn", "- CI hiệu chỉnh Nadeau–Bengio là xấp xỉ; độ bao phủ thực tế chưa được kiểm chứng bằng mô phỏng.",
              "- Các lần lặp dùng chung một bộ dữ liệu hữu hạn; không bao phủ biến thiên quần thể/thiết bị/bệnh viện.",
              "- Không có locked test hay ngoại kiểm độc lập.", "- Kết quả không phải kiểm chứng lâm sàng."]
    return "\n".join(lines) + "\n"


def banner(c, doc):
    comp = table_current_official(c)
    return f"""{BEGIN}
> **REVISION V2 — số liệu hiện hành.** Khối này được sinh tự động từ `reports/results/` ({c['results_summary']['generated_at_utc']}).
> Các con số/diễn giải nằm bên dưới khối này là **HISTORICAL** (phiên bản trước revision V2) và có thể đã bị thay thế.
> Đây là research prototype, không phải hệ thống chẩn đoán y khoa. Chi tiết: `reports/STATISTICAL_VALIDATION.md`, `reports/revision_v2/`.

**Hiệu năng hiện hành (Repeated Nested CV, RESEARCH):**

{comp}

**Split Conformal (test độc lập):**

{table_conformal(c)}

**Kiểm thử:**

{table_tests(c)}
{END}
"""


def inject(path, block):
    text = open(path, encoding="utf-8").read()
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n?", re.S)
    if pat.search(text):
        new = pat.sub(lambda m: block, text, count=1)
    else:
        lines = text.split("\n")
        i = 0
        while i < len(lines) and not lines[i].startswith("#"):
            i += 1
        new = "\n".join(lines[:i + 1]) + "\n\n" + block + "\n" + "\n".join(lines[i + 1:])
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)


def generate(log=print):
    c = load_central()
    with open(os.path.join(RESULTS_DIR, "results_tables.md"), "w", encoding="utf-8") as f:
        f.write(results_tables(c))
    with open(os.path.join(ROOT, "reports", "STATISTICAL_VALIDATION.md"), "w", encoding="utf-8") as f:
        f.write(statistical_validation(c))
    targets = ["README.md", "reports/final_report.md", "reports/project_evaluation.md", "reports/DEFENSE_READINESS.md",
               "reports/VERIFICATION_STATUS.md"] + [f"reports/model_cards/{d}_model_card.md" for d in DATASETS]
    n = 0
    for t in targets:
        p = os.path.join(ROOT, t)
        if os.path.exists(p):
            inject(p, banner(c, t))
            n += 1
    log(f"generated results_tables.md, STATISTICAL_VALIDATION.md, injected banner into {n} docs")


if __name__ == "__main__":
    generate()
