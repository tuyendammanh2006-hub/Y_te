"""
narrative.py — sinh RESEARCH_REVISION_SUMMARY.md từ reports/results/ (revision V2, Phase 11).
Mọi số liệu lấy từ JSON trung tâm; thiếu kết quả ⇒ in "NOT COMPLETED". Phần diễn giải được đánh dấu rõ là GIẢ THUYẾT khi chưa kiểm chứng.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reporting.results_loader import ROOT, load_central
from reporting import report_generator as rg

NC = "NOT COMPLETED"


def cur(c, d, track, metric="roc_auc", model="nested_selected"):
    for r in c["model_metrics"]["records"]:
        if (r["category"] == "current_official" and r["dataset_id"] == d and r["track"] == track and r["metric"] == metric and r["model_id"] == model):
            return r
    return None


def hist(c, d, track="full", metric="roc_auc_pooled_outer_oof"):
    for r in c["model_metrics"]["records"]:
        if r["category"] == "historical" and r["dataset_id"] == d and r["track"] == track and r["metric"] == metric:
            return r
    return None


def fmt_cur(r):
    return NC if r is None else f"{r['estimate']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"


def _lv(c, d):
    x = c["dataset_quality_results"]["label_validity_extended"].get(d)
    return x["data"] if x else None


def _noise(c):
    n = c["dataset_quality_results"].get("label_noise_experiment")
    return n["data"] if n else None


def _flag(n, d, t, rho):
    for r in n["dataset_level_detection"]:
        if r["dataset"] == d and r["noise_type"] == t and abs(r["noise_level"] - rho) < 1e-9:
            return r["ds_flag_rate"]
    return None


def _inst(n, d, t, rho):
    for r in n["instance_level_detection"]:
        if r["dataset"] == d and r["noise_type"] == t and abs(r["noise_level"] - rho) < 1e-9:
            return r
    return None


def _mi(n, d, t, rho):
    for r in n["model_impact"]:
        if r["dataset"] == d and r["noise_type"] == t and abs(r["noise_level"] - rho) < 1e-9:
            return r["auc_clean_eval_mean"]
    return None


def _p(x, k=2):
    return NC if x is None else f"{x:.{k}f}"


def _coverage_sentence(c):
    below, within = [], []
    worst = None
    for t in c["conformal_results"]["current_official"]:
        lo, hi = t["independent_test_coverage_ci95"]
        (within if lo <= t["target_coverage"] <= hi else below).append(t["tag"])
        for k in ("coverage_class_positive", "coverage_class_negative"):
            v = t[k]
            if worst is None or v < worst[0]:
                worst = (v, t["tag"], k.replace("coverage_class_", ""))
    s = (f"Coverage trên test độc lập có CI Clopper–Pearson chứa mục tiêu ở: {', '.join(within) or 'không bài nào'}; "
         f"CI KHÔNG chứa mục tiêu ở: {', '.join(below) or 'không bài nào'} (một lần chia mỗi bài toán). ")
    if worst:
        s += f"Coverage theo lớp thấp nhất: {worst[0]:.3f} (lớp {worst[2]}, {worst[1]}) — coverage theo lớp không được đảm bảo."
    return s


def rq1(c):
    out = ["### RQ1 — Đánh giá chất lượng dữ liệu có phát hiện nhãn không đáng tin trước khi huấn luyện?", ""]
    h = _lv(c, "hypertension")
    if h:
        sb = next(s for s in h["defining_feature_stats"] if s["feature"] == "Systolic_BP")
        db = next(s for s in h["defining_feature_stats"] if s["feature"] == "Diastolic_BP")
        k = h["label_feature_consistency"][0]
        out.append(f"- **Hypertension Kaggle:** AUC đơn biến của SBP = {sb['auc_raw_direction']:.4f} (CI 95% [{sb['auc_ci95'][0]:.4f}, {sb['auc_ci95'][1]:.4f}]) và DBP = {db['auc_raw_direction']:.4f} "
                   f"([{db['auc_ci95'][0]:.4f}, {db['auc_ci95'][1]:.4f}]); Cohen d của SBP = {sb['cohens_d']:.4f} ([{sb['cohens_d_ci95'][0]:.4f}, {sb['cohens_d_ci95'][1]:.4f}]). "
                   f"So với quy tắc ACC/AHA: agreement {k['agreement']:.3f}, κ = {k['cohens_kappa']:.3f}. AUC đơn biến cao nhất của BẤT KỲ biến số nào = {h['max_univariate_auc_any_numeric_feature']:.4f}. "
                   "Bằng chứng này nhất quán với việc nhãn không liên hệ với các biến cốt lõi của bộ dữ liệu; nó **không** chứng minh nhãn được sinh ngẫu nhiên hoàn toàn và không xác định được nguồn gốc dữ liệu.")
    d_ = _lv(c, "diabetes")
    if d_ and d_["label_feature_consistency"]:
        k = d_["label_feature_consistency"][0]
        out.append(f"- **Diabetes:** nhãn khớp quy tắc '{k['rule']}' ở mức agreement {k['agreement']:.3f}, κ = {k['cohens_kappa']:.3f} (nhãn không trùng quy tắc chuẩn; nguyên nhân chưa xác minh).")
    n = _noise(c)
    if n:
        out.append("- **Phát hiện nhiễu có chủ đích:** tỉ lệ lần chạy bị Label Validity gắn cờ (ρ = mức nhiễu danh nghĩa):")
        out.append("")
        out.append("| Dataset | Dạng nhiễu | ρ=0 (báo động giả) | ρ=20% | ρ=30% | ρ=40% |")
        out.append("|---|---|---|---|---|---|")
        for d in ("hypertension_nhanes", "cardio", "diabetes"):
            for t in ("symmetric", "random_flip", "feature_dependent", "class_dependent"):
                out.append(f"| {d} | {t} | {_p(_flag(n, d, t, 0.0))} | {_p(_flag(n, d, t, 0.2))} | {_p(_flag(n, d, t, 0.3))} | {_p(_flag(n, d, t, 0.4))} |")
        out += ["", "Kết luận: detector mức dataset là **bộ phát hiện thô** (không có báo động giả ở ρ=0 trong thí nghiệm này, nhưng chỉ gắn cờ khi nhiễu đủ lớn; "
                "nhiễu phụ thuộc lớp hầu như không bị phát hiện). Trả lời RQ1: có, với trường hợp 'nhãn mất liên hệ với biến định nghĩa' (Hypertension Kaggle), "
                "nhưng **không** với nhiễu nhãn mức thấp/vừa."]
    else:
        out.append(f"- Thí nghiệm nhiễu có chủ đích: {NC}.")
    return out


def rq2(c):
    out = ["", "### RQ2 — Nhiễu nhãn ảnh hưởng thế nào đến hiệu năng mô hình và chỉ báo chất lượng?", ""]
    n = _noise(c)
    if not n:
        return out + [NC]
    out += ["Huấn luyện trên nhãn nhiễu, đánh giá trên nhãn gốc (LightGBM, 3-fold, nhiễu đối xứng; mean qua 3 seed):", "",
            "| Dataset | ρ=0 | ρ=10% | ρ=20% | ρ=30% | ρ=40% |", "|---|---|---|---|---|---|"]
    for d in ("hypertension_nhanes", "cardio", "diabetes"):
        out.append(f"| {d} | " + " | ".join(_p(_mi(n, d, "symmetric", r), 3) for r in (0.0, 0.1, 0.2, 0.3, 0.4)) + " |")
    out += ["", "Detector mức từng mẫu (confident-learning-style, ρ=20% đối xứng):", "", "| Dataset | Precision | Recall | Specificity | F1 | ROC-AUC | Tỉ lệ gắn cờ ở dữ liệu gốc (ρ=0) |", "|---|---|---|---|---|---|---|"]
    for d in ("hypertension_nhanes", "cardio", "diabetes"):
        r, r0 = _inst(n, d, "symmetric", 0.2), _inst(n, d, "symmetric", 0.0)
        if r and r0:
            out.append(f"| {d} | {r['precision_mean']:.3f} | {r['recall_mean']:.3f} | {r['specificity_mean']:.3f} | {r['f1_mean']:.3f} | {r['roc_auc_mean']:.3f} | {r0['flag_rate_mean']:.3f} |")
    out += ["", "Hiệu năng suy giảm chậm ở nhiễu thấp và nhanh khi nhiễu cao; detector mức mẫu có recall cao nhưng precision thấp và gắn cờ một phần lớn hàng của dữ liệu gốc, nên chỉ phù hợp để **ưu tiên rà soát**, không để tự động loại mẫu."]
    return out


def rq3(c):
    out = ["", "### RQ3 — Khung đánh giá có giá trị ngoài kiểm tra chất lượng truyền thống?", ""]
    h = c["dataset_quality_results"].get("health_score_sensitivity")
    if not h:
        return out + [NC]
    h = h["data"]
    out.append(f"Discrimination AUC (tách dữ liệu nhiễu đối xứng khỏi dữ liệu sạch bằng 100 − Health Score; 0.5 = không phân biệt): Full = {h['mean_discrimination_full']:.3f}; "
               f"Traditional only = {h['mean_discrimination_traditional_only']:.3f}; Without Label Validity = {h['mean_discrimination_without_label_validity']:.3f}; Label Validity only = {h['mean_discrimination_label_validity_only']:.3f}.")
    rows = {(r["dataset"], r["variant"]): r["score"] for r in h["real_data_scores"]}
    full, nolv = rows.get(("hypertension", "Full")), rows.get(("hypertension", "Without Label Validity"))
    if full is not None and nolv is not None:
        out.append(f"Trên dữ liệu thật, điểm Hypertension Kaggle = {full:.1f} (Full) so với {nolv:.1f} khi bỏ Label Validity: thành phần này làm điểm tụt {nolv - full:.1f} điểm cho bộ dữ liệu này (các kiểm tra truyền thống không phản ánh vấn đề nhãn).")
    out.append("Lưu ý: nhiễu đối xứng làm tỉ lệ lớp tiến về cân bằng nên check Class Balance có thể làm điểm **tăng** (Diabetes), khiến nhóm 'truyền thống' phân biệt dưới 0.5. Health Score là heuristic với trọng số chủ quan; kết luận chỉ áp dụng cho 3 dataset và nhiễu nhân tạo ở đây.")
    return out


def rq4(c):
    out = ["", "### RQ4 — Đặc trưng chẩn đoán đầy đủ so với sàng lọc", "", "| Dataset | Track | Repeated Nested CV (hiện hành) ROC-AUC [CI] | Nested 1 lần (lịch sử) |", "|---|---|---|---|"]
    for d in ("diabetes", "cardio"):
        for t in ("full", "screening"):
            r, h = cur(c, d, t), hist(c, d, t)
            out.append(f"| {d} | {t} | {fmt_cur(r)} | {NC if h is None else f'{h['estimate']:.4f}'} |")
    out += ["", "AUC của Diabetes Track B (có HbA1c, glucose — gần với định nghĩa nhãn) **không** được dùng để nói về phát hiện sớm; Track A (sàng lọc) cho mức hiệu năng thực tế hơn cho mục đích sàng lọc. "
            "Lý do giảm AUC khi bỏ HbA1c/glucose khớp với việc hai biến này mang phần lớn thông tin định nghĩa nhãn — đây là diễn giải hợp lý, không phải kết luận nhân quả."]
    return out


def rq5(c):
    out = ["", "### RQ5 — Độ vững của ước lượng qua nested CV và đánh giá độc lập", "", "| Dataset | ROC-AUC [CI hiệu chỉnh Nadeau–Bengio] | SD giữa repeat (pooled) | Nửa độ rộng CI |", "|---|---|---|---|"]
    for e in c["experiment_manifest"]["experiments"]:
        if e["experiment_id"] != "repeated_nested_cv_research" or e["track"] != "full":
            continue
        r = cur(c, e["dataset_id"], "full")
        sd = None
        import json
        s = json.load(open(os.path.join(ROOT, e["artifact_dir"], "summary.json"), encoding="utf-8"))
        sd = s["nested_selected_model_metrics"]["roc_auc"]["sd_over_repeats_pooled"] if s.get("nested_selected_model_metrics") else None
        if r:
            out.append(f"| {e['dataset_id']} | {fmt_cur(r)} | {NC if sd is None else f'{sd:.5f}'} | {(r['ci_upper'] - r['ci_lower']) / 2:.4f} |")
    out += ["", "SD giữa các repeat nhỏ hơn nhiều nửa độ rộng CI hiệu chỉnh: các repeat dùng chung dữ liệu nên SD này **đánh giá thấp** độ bất định và không được báo cáo như sai số chuẩn.",
            "", "Split Conformal trên test độc lập (một lần chia mỗi bài toán):", "", rg.table_conformal(c), "",
            _coverage_sentence(c),
            "NHANES **không** phải ngoại kiểm của các dataset còn lại (endpoint dẫn xuất, quần thể khác); vì vậy chưa có đánh giá cohort độc lập đúng nghĩa."]
    return out


def discussion(c):
    out = ["## Thảo luận (giả thuyết nào đã kiểm chứng, giả thuyết nào chưa)", ""]
    cc, dd = cur(c, "cardio", "full"), cur(c, "diabetes", "full")
    out.append(f"- **Cardio** (AUC {fmt_cur(cc)}): hiệu năng trung bình khá, các mô hình cây hơn LogisticRegression chỉ một khoảng nhỏ (xem bảng so sánh ghép cặp) và vượt xa baseline Age-only/Age+BMI. "
               "Giả thuyết (CHƯA kiểm chứng): tín hiệu chủ yếu đến từ huyết áp, tuổi, cholesterol; các đặc trưng tự khai báo nhiễu nên trần hiệu năng thấp. Bản cleaned có can thiệp giá trị chưa được tài liệu hoá (101 cặp huyết áp bị đảo) nên cần thận trọng.")
    out.append(f"- **Diabetes Full** (AUC {fmt_cur(dd)}): cao vì HbA1c và glucose gần với định nghĩa chẩn đoán; không phải năng lực dự đoán sớm. Xác suất không hiệu chuẩn (class_weight), ECE cao trước khi hiệu chuẩn lại.")
    out.append("- **Diabetes Screening:** AUC thấp hơn rõ khi bỏ biến xét nghiệm (bảng RQ4), phù hợp với giả thuyết ở trên.")
    out.append("- **Hypertension Kaggle:** gần ngẫu nhiên trên mọi mô hình; thí nghiệm nhãn/biến cốt lõi nhất quán với việc nhãn không liên hệ với dữ liệu — dùng như case study chất lượng dữ liệu, không như mô hình ứng dụng.")
    out.append("- **Vai trò NHANES:** endpoint dẫn xuất từ huyết áp đo được, ngoại trừ chính biến định nghĩa; hiệu năng khiêm tốn và LogisticRegression không kém các mô hình cây; không phải kiểm chứng lâm sàng.")
    out.append("- **Tác động chất lượng nhãn:** xem RQ1–RQ3; chất lượng nhãn kém làm hiệu năng giảm nhưng chỉ bị phát hiện khi nhiễu lớn.")
    out.append("- **Fairness:** chênh lệch theo nhóm tuổi lớn hơn nhiều chênh lệch theo giới tính ở các dataset có tuổi là yếu tố nguy cơ mạnh; điều này phản ánh khác biệt tỉ lệ nền và không thể đồng thời thoả mọi tiêu chí công bằng (xem `reports/results/fairness_results.json`).")
    out.append("- **Khái quát hoá:** giới hạn bởi một cohort/dataset mỗi bài toán, nguồn Kaggle chưa xác minh; cần cohort ngoại kiểm có cùng định nghĩa endpoint.")
    return out


def build(c=None):
    c = c or load_central()
    gen = c["results_summary"]["generated_at_utc"]
    L = ["# RESEARCH REVISION SUMMARY (revision V2)", "",
         f"Tự sinh từ `reports/results/` ({gen}) bởi `src/reporting/narrative.py`. Mọi con số truy được tới artifact trong `reports/experiments/`. "
         "Đây là research prototype, không phải hệ thống chẩn đoán y khoa.", "",
         "## Tiêu đề bài báo đề xuất", "*A Data-Quality-Aware Machine Learning Framework for Multi-Disease Risk Screening: Label Validity Assessment, Nested Cross-Validation, and Independent Dataset Evaluation.* "
         "(Lưu ý: 'Independent Dataset Evaluation' hiện chỉ gồm split độc lập trong cùng dataset; chưa có cohort ngoại kiểm thật.)", "",
         "## Kết quả hiện hành", rg.table_current_official(c), "", "## Câu hỏi nghiên cứu", ""]
    for f in (rq1, rq2, rq3, rq4, rq5):
        L += f(c)
    L += [""] + discussion(c)
    L += ["", "## Kiểm thử", rg.table_tests(c)]
    return "\n".join(L) + "\n"


def generate():
    c = load_central()
    with open(os.path.join(ROOT, "reports", "RESEARCH_REVISION_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(build(c))
    print("wrote reports/RESEARCH_REVISION_SUMMARY.md")



# ---------------------------------------------------------------------------
# REVISION_CHANGELOG + RESEARCH_READINESS (reports/revision_v2/)
# ---------------------------------------------------------------------------
FILES_MODIFIED = [
    ("src/advanced_evaluation.py", "bootstrap_auc_ci đổi nhãn 'Conditional OOF Bootstrap CI' + giới hạn diễn giải; DeLong/McNemar OOF gắn EXPLORATORY"),
    ("app/main.py", "Prediction Set (Split Conformal) tách khỏi xác suất; coverage mục tiêu/calibration/test độc lập; empty ≠ negative; nhãn EXPLORATORY; mục 3.4b Repeated CV; Label Validity/Label Noise/Health Score; Fairness/Robustness/Calibration mở rộng; cảnh báo 'research prototype'; giới hạn SHAP/Recourse/Composite/Embedding"),
    ("src/recourse.py, src/composite_risk.py, src/embedding.py, src/explain.py", "thêm EVIDENCE_LIMITS (counterfactual không phải bằng chứng can thiệp; giả định độc lập của composite; embedding chưa có kiểm chứng sinh học; SHAP không phải nhân quả)"),
    ("data/raw/DATA_PROVENANCE.md", "bảng provenance theo dataset, UNVERIFIED SOURCE METADATA, lineage Cardio raw→cleaned, lưu ý NHANES"),
    ("README.md, reports/final_report.md, project_evaluation.md, DEFENSE_READINESS.md, VERIFICATION_STATUS.md, reports/model_cards/*.md", "chèn khối AUTO-GENERATED (từ reports/results/); nội dung cũ giữ nguyên và được coi là HISTORICAL"),
    ("requirements.txt", "thêm matplotlib (ghim cũ giữ nguyên)"),
]
FILES_NEW = [
    "src/eval_metrics.py, src/stat_tests.py (DeLong, McNemar, Nadeau–Bengio, Holm, CI hiệu chỉnh)",
    "src/repeated_nested_cv.py (Repeated Nested CV, baseline, checkpoint/resume, QUICK/RESEARCH)",
    "src/split_conformal.py (Split Conformal + FrozenConformalPredictor)",
    "src/label_validity_extended.py, src/label_noise_experiment.py, src/health_score_analysis.py",
    "src/fairness_extended.py, src/robustness_extended.py, src/calibration_extended.py, src/embedding_evaluation.py, src/leakage_audit.py",
    "src/reporting/{results_loader,report_generator,validation,narrative}.py (Single Source of Truth)",
    "src/revision_tools/{make_inventory,build_provenance}.py",
    "tests/test_{stat_tests,repeated_nested_cv,split_conformal,label_noise_experiment,leakage_prevention,data_integrity_v2,reporting_ssot,dashboard_v2}.py",
    "data/raw/{PROVENANCE_GAP_TABLE.md,provenance_registry.json}; models/conformal/*",
    "reports/{METHODOLOGY_REVISED,STATISTICAL_VALIDATION,THREATS_TO_VALIDITY,REPRODUCIBILITY_GUIDE,RESEARCH_REVISION_SUMMARY}.md; reports/results/*; reports/experiments/*; reports/revision_v2/*",
    "requirements-revision-v2.txt",
]


def _exp_status(c):
    rows = ["| Thí nghiệm | Dataset / Track | Trạng thái | Repeats |", "|---|---|---|---|"]
    seen = set()
    for e in c["experiment_manifest"]["experiments"]:
        if e["experiment_id"] == "repeated_nested_cv_research":
            rows.append(f"| Repeated Nested CV (research) | {e['dataset_id']} / {e['track']} | {e['status']} | {e['repeats_completed']}/{e['repeats_planned']} |")
            seen.add((e["dataset_id"], e["track"]))
    for d, t in [("cardio", "full"), ("diabetes", "full"), ("diabetes", "screening"), ("hypertension", "full"), ("hypertension_nhanes", "full"), ("cardio", "screening")]:
        if (d, t) not in seen:
            rows.append(f"| Repeated Nested CV (research) | {d} / {t} | NOT COMPLETED | 0 |")
    return "\n".join(rows)


def _before_after(c):
    rows = ["| Dataset | Track | TRƯỚC: nested 1 lần, AUC pooled (lịch sử) | TRƯỚC: Conditional OOF bootstrap CI | SAU: Repeated Nested CV AUC [CI hiệu chỉnh] |", "|---|---|---|---|---|"]
    for d in ("cardio", "diabetes", "hypertension", "hypertension_nhanes"):
        for t in ("full", "screening"):
            h = hist(c, d, t)
            if not h:
                continue
            b = None
            for r in c["model_metrics"]["records"]:
                if r["category"] == "exploratory" and r["dataset_id"] == d and r["metric"] == "roc_auc_conditional_oof_bootstrap" and t == "full":
                    b = r
            bs = "—" if b is None else f"{b['estimate']:.4f} [{b['ci_lower']:.4f}, {b['ci_upper']:.4f}]"
            rows.append(f"| {d} | {t} | {h['estimate']:.4f} | {bs} | {fmt_cur(cur(c, d, t))} |")
    return "\n".join(rows)


def changelog(c):
    L = ["# REVISION CHANGELOG (revision V2)", "", f"Tự sinh từ `reports/results/` ({c['results_summary']['generated_at_utc']}).", "",
         "## Lỗi/rủi ro phương pháp đã xử lý", "",
         "| # | Vấn đề | Cách xử lý | Trạng thái |", "|---|---|---|---|",
         "| B1 | Bootstrap CI trên OOF bị diễn giải như độ bất định của quy trình | Đổi tên Conditional OOF Bootstrap CI + giới hạn; thêm Repeated Nested CV với CI Nadeau–Bengio | Đã xử lý (cấu hình RESEARCH, xem bảng trạng thái) |",
         "| B2 | Conformal tính q_hat và coverage trên cùng dữ liệu | Split Conformal train/calibration/test; kết quả cũ giữ ở EXPLORATORY | Đã xử lý |",
         "| B3 | Dashboard áp q_hat của OOF lên mô hình refit 100% | Dashboard dùng mô hình ĐÓNG BĂNG + q_hat riêng; phân biệt Prediction Probability/Set | Đã xử lý |",
         "| B4 | Chọn cặp mô hình từ OOF rồi kiểm định DeLong/McNemar | Cặp định nghĩa trước + Nadeau–Bengio + Holm; DeLong/McNemar cũ → EXPLORATORY; DeLong/McNemar mới chỉ cho locked test | Đã xử lý (chưa có locked test để chạy xác nhận) |",
         "| B5 | N_TESTS hardcode cho Bonferroni | Holm theo family định nghĩa trước | Đã xử lý ở thí nghiệm mới; hằng số cũ còn trong kết quả lịch sử |",
         "| B7 | Health Score chưa có sensitivity/ablation | `health_score_analysis.py` | Đã thực hiện (phạm vi 3 dataset, nhiễu nhân tạo) |",
         "| B9 | Tuyên bố vượt bằng chứng (SHAP, recourse, composite, embedding) | EVIDENCE_LIMITS + cảnh báo Dashboard; đánh giá embedding | Đã xử lý ở mức ngôn ngữ/cảnh báo |",
         "| — | Báo cáo/README không đồng bộ (vd. README 0.4993 vs metadata 0.4990; VERIFICATION_STATUS 125 vs 128 test) | SSOT + `validation.py` cảnh báo số cũ không khớp; khối AUTO-GENERATED; số cũ giữ lại HISTORICAL | Một phần: văn bản cũ chưa viết lại từng câu |", "",
         "## File đã sửa", ""]
    L += [f"- `{a}` — {b}" for a, b in FILES_MODIFIED]
    L += ["", "## File mới", ""] + [f"- {x}" for x in FILES_NEW]
    L += ["", "## Thí nghiệm đã chạy / chưa chạy", "", _exp_status(c), "",
          "Đã chạy (một lần mỗi cấu hình): Split Conformal (6 bài toán, test độc lập), Label validity mở rộng (4 dataset), Controlled Label Noise (3 dataset × 4 dạng × 6 mức × 10 seed; model impact 3 seed), Health Score sensitivity/ablation, Fairness/Calibration/Robustness mở rộng, Embedding evaluation, Leakage audit.", "",
          "**Chưa chạy / chưa hoàn thành:** cấu hình 'full' tối đa (nhiều repeat hơn, RandomForest trên Hypertension Kaggle); DeLong/McNemar xác nhận trên locked test (không có locked test); Group CV; kiểm chứng độc lập về độ bao phủ thực tế của CI hiệu chỉnh; kiểm tra giải nén/chạy trên máy khác; kiểm tra Dashboard bằng trình duyệt thật; xác minh nguồn gốc dataset Kaggle.", "",
          "## Kết quả trước / sau (so sánh hợp lệ: cùng dữ liệu, khác cách ước lượng độ bất định)", "", _before_after(c), "",
          "Giá trị 'TRƯỚC' không bị thay đổi. Chênh lệch giữa hai cột AUC chủ yếu do cách chia fold/seed; CI hiệu chỉnh rộng hơn CI bootstrap có điều kiện.", "",
          "## Kết quả kiểm thử", "", rg.table_tests(c), "",
          "Baseline trước revision: 128 passed, 90 warnings, 28.76s (`baseline_test_results.txt`).", "",
          "## Vấn đề chưa giải quyết", "",
          "- Nguồn gốc/license/version của 3 dataset Kaggle và quy tắc raw→cleaned của Cardio (`data/raw/PROVENANCE_GAP_TABLE.md`).",
          "- 37 hàng NHANES BPDiaAve=0 và 11 hàng trùng Diabetes sau `clean()` chưa sửa (tránh đổi kết quả lịch sử).",
          "- Chưa có cohort ngoại kiểm / locked test; chưa dùng Group CV cho các vector đặc trưng trùng (Cardio ≈2.3% hàng test).",
          "- Detector nhiễu nhãn có độ nhạy thấp với nhiễu mức thấp/vừa và nhiễu phụ thuộc lớp; detector mức mẫu có precision thấp.",
          "- Các pickle trong `models/` cũ tạo bằng scikit-learn 1.8.0 (InconsistentVersionWarning khi nạp bằng 1.9.1).",
          "- Văn bản cũ trong báo cáo/model cards chưa được viết lại từng câu; chỉ có khối AUTO-GENERATED mới và nhãn HISTORICAL."]
    return "\n".join(L) + "\n"


def readiness(c):
    cc, dd, hh, nn = (cur(c, d, "full") for d in ("cardio", "diabetes", "hypertension", "hypertension_nhanes"))
    done = sum(1 for e in c["experiment_manifest"]["experiments"] if e["experiment_id"] == "repeated_nested_cv_research" and e.get("official"))
    t = c["experiment_manifest"].get("final_test_run", {})
    ts = "NOT RUN" if not t or t.get("status") == "NOT RUN" else f"{t['passed']} passed / {t['failed']} failed / {t['skipped']} skipped"
    L = ["# RESEARCH READINESS (revision V2)", "",
         f"Tự đánh giá, sinh từ `reports/results/` ({c['results_summary']['generated_at_utc']}). Không phải đánh giá của chuyên gia bên ngoài.", "",
         "| Tiêu chí | Đánh giá | Căn cứ |", "|---|---|---|",
         f"| Methodological validity | Khá, còn hạn chế | Preprocessing fit trong fold; selection trong inner CV; Repeated Nested CV hoàn thành {done} cấu hình official; chưa có locked test/Group CV |",
         "| Statistical validity | Khá | CI Nadeau–Bengio, so sánh ghép cặp định nghĩa trước + Holm, Split Conformal có test độc lập; DeLong/McNemar cũ chỉ EXPLORATORY; chưa kiểm chứng độ bao phủ CI bằng mô phỏng |",
         "| Data provenance | Yếu | 3/4 dataset UNVERIFIED SOURCE METADATA; lineage Cardio raw→cleaned không có tài liệu |",
         f"| Reproducibility | Khá | Seed/config/env lưu theo thí nghiệm; checkpoint/resume; SSOT + validation; chưa kiểm tra trên máy khác; test: {ts} |",
         "| Scientific contribution | Có tiềm năng, chưa đủ mạnh | Điểm mạnh: nhãn/ground truth rõ trong thí nghiệm nhiễu, ablation Health Score, quy trình thống kê. Hạn chế: detector nhạy thấp với nhiễu thấp/vừa và nhiễu phụ thuộc lớp; Health Score heuristic; 3 dataset |",
         "| External validity | Yếu | Không có cohort độc lập cùng endpoint; NHANES endpoint dẫn xuất, dữ liệu resample không trọng số |",
         "| Publication readiness | Chưa sẵn sàng nộp | Cần xác minh nguồn dữ liệu, cohort ngoại kiểm, mở rộng thí nghiệm nhiễu (độ nhạy, detector mạnh hơn), kiểm chứng CI bằng mô phỏng, đánh giá độc lập của người ngoài |", "",
         "## Điều kiện nghiệm thu theo prompt", "",
         "| Hạng mục | Trạng thái |", "|---|---|",
         "| Kiểm tra baseline | Hoàn thành |",
         "| Sửa diễn giải Bootstrap CI | Hoàn thành |",
         f"| Đánh giá biến thiên quy trình huấn luyện | {'Hoàn thành một phần (cấu hình RESEARCH; ' + str(done) + ' cấu hình official)'} |",
         "| Tách calibration/test trong Conformal | Hoàn thành |",
         "| Sửa phương pháp kiểm định so sánh mô hình | Hoàn thành ở mức thiết kế + thí nghiệm mới; xác nhận trên locked test: NOT COMPLETED |",
         "| Model-selection bias | Đã xử lý trong thiết kế mới; kết quả cũ gắn EXPLORATORY |",
         "| Dataset Provenance ở mức có bằng chứng | Một phần (GAP còn mở) |",
         "| Controlled Label Noise | Hoàn thành |",
         "| Sensitivity Analysis Health Score | Hoàn thành (phạm vi hạn chế) |",
         "| Kiểm tra Data Leakage | Hoàn thành ở mức kiểm tra/test; Group CV chưa làm |",
         "| Single Source of Truth | Hoàn thành; văn bản cũ chưa viết lại từng câu |",
         "| Đồng bộ Model Cards và báo cáo | Một phần (khối AUTO-GENERATED) |",
         "| Cập nhật Dashboard | Hoàn thành (kiểm bằng AppTest, không bằng trình duyệt) |",
         "| Unit tests mới | Hoàn thành |",
         f"| Full test suite | {ts} |",
         "| ZIP hoàn chỉnh | xem trạng thái cuối trong phản hồi |"]
    return "\n".join(L) + "\n"


def generate_revision_docs():
    c = load_central()
    d = os.path.join(ROOT, "reports", "revision_v2")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "REVISION_CHANGELOG.md"), "w", encoding="utf-8") as f:
        f.write(changelog(c))
    with open(os.path.join(d, "RESEARCH_READINESS.md"), "w", encoding="utf-8") as f:
        f.write(readiness(c))
    print("wrote reports/revision_v2/REVISION_CHANGELOG.md, RESEARCH_READINESS.md")


if __name__ == "__main__":
    generate()
    generate_revision_docs()
