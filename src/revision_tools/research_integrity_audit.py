"""Research-integrity audit for Y_te_v2 revision V3.

This audit does not retrain models and never overwrites the legacy SSOT.
It compares legacy_v2 and strict_v3 cleaning policies, records raw-source
hashes, quantifies known data defects, and links baseline / Group-CV evidence.

Run from project root:
    python src/revision_tools/research_integrity_audit.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from config import DISEASE_CONFIGS  # noqa: E402
from data_pipeline import clean, load_raw  # noqa: E402

REPORT_DIR = ROOT / "reports" / "revision_v4"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_hash(relative: str) -> str:
    path = ROOT / relative
    return sha256(path) if path.exists() else "MISSING"


def _clean_summary(disease: str, policy: str) -> dict[str, Any]:
    raw = load_raw(disease)
    out = clean(disease, raw, policy=policy)
    cfg = DISEASE_CONFIGS[disease]
    return {
        "policy": policy,
        "n_rows": int(len(out)),
        "n_features": int(len(cfg["numeric_features"] + cfg["categorical_features"])),
        "positive_count": int(out["_label"].sum()),
        "positive_rate": float(out["_label"].mean()),
        "full_row_duplicates_after_clean": int(out.duplicated().sum()),
        "age_lt_1_count": int((out["age"] < 1).sum()) if disease == "diabetes" else None,
        "nhanes_dbp_nonpositive_count": int((out["BPDiaAve"] <= 0).sum()) if disease == "hypertension_nhanes" else None,
    }


def _cardio_raw_cleaned_audit() -> dict[str, Any]:
    raw_path = ROOT / "data/raw/cardio_train.csv"
    cleaned_path = ROOT / "data/raw/cardio_train_cleaned.csv"
    raw = pd.read_csv(raw_path, sep=";")
    cleaned = pd.read_csv(cleaned_path)
    common = raw.merge(cleaned, on="id", suffixes=("_raw", "_clean"), how="inner")
    changed = (common["ap_hi_raw"] != common["ap_hi_clean"]) | (common["ap_lo_raw"] != common["ap_lo_clean"])
    changed_rows = common.loc[changed]
    exact_swaps = (changed_rows["ap_hi_raw"] == changed_rows["ap_lo_clean"]) & (
        changed_rows["ap_lo_raw"] == changed_rows["ap_hi_clean"]
    )
    sign_corrections = ((common["ap_hi_raw"] < 0) & (common["ap_hi_clean"] == common["ap_hi_raw"].abs()) &
                        (common["ap_lo_raw"] == common["ap_lo_clean"]))
    removed_ids = int((~raw["id"].isin(cleaned["id"])).sum())
    return {
        "raw_file": "data/raw/cardio_train.csv",
        "raw_separator": ";",
        "cleaned_file": "data/raw/cardio_train_cleaned.csv",
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "ids_removed_before_current_pipeline": removed_ids,
        "common_ids": int(len(common)),
        "rows_with_sbp_or_dbp_changed": int(changed.sum()),
        "exact_sbp_dbp_swaps": int(exact_swaps.sum()),
        "negative_systolic_values_changed_to_absolute_value": int(sign_corrections.sum()),
        "current_pipeline_rows_after_additional_cleaning": int(len(clean("cardio", cleaned, policy="legacy_v2"))),
        "interpretation": (
            "Các thay đổi được đo trực tiếp khi đối chiếu hai tệp. Chúng không chứng minh quy tắc xử lý gốc, "
            "người thực hiện hoặc lý do loại từng ID. Cần notebook/script nguồn để đóng provenance gap."
        ),
    }


def _nhanes_preclean_audit() -> dict[str, Any]:
    raw = load_raw("hypertension_nhanes")
    adult = raw.loc[raw["Age"] >= 18].drop_duplicates(subset="ID", keep="first")
    cfg = DISEASE_CONFIGS["hypertension_nhanes"]
    model_cols = cfg["numeric_features"] + cfg["categorical_features"]
    complete = adult.dropna(subset=["BPSysAve", "BPDiaAve"] + model_cols)
    return {
        "raw_rows": int(len(raw)),
        "adult_unique_id_rows": int(len(adult)),
        "nonpositive_dbp_after_adult_id_dedup": int((adult["BPDiaAve"].fillna(1) <= 0).sum()),
        "complete_case_before_bp_validity_filter": int(len(complete)),
        "nonpositive_dbp_in_legacy_model_eligible_rows": int((complete["BPDiaAve"] <= 0).sum()),
        "complete_case_after_bp_validity_filter": int(((complete["BPSysAve"] > 0) & (complete["BPDiaAve"] > 0)).sum()),
        "interpretation": (
            "Số hàng không hợp lệ phụ thuộc tầng lọc. Trong 4.177 hàng complete-case đang dùng ở legacy_v2, "
            "có 19 hàng BPDiaAve=0; strict_v3 loại các hàng SBP/DBP không dương trước khi suy nhãn."
        ),
    }


def _baseline_summary() -> list[dict[str, Any]]:
    rows = []
    root = ROOT / "reports/experiments/repeated_nested_cv/research"
    for dataset in ["cardio", "cardio_screening", "diabetes", "diabetes_screening", "hypertension", "hypertension_nhanes"]:
        p = root / dataset / "summary.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        metrics = d.get("nested_selected_model_metrics", {}).get("roc_auc", {})
        for item in d.get("nested_selected_vs_simple_baselines", []):
            rows.append({
                "dataset_track": dataset,
                "baseline": item["model_b"],
                "delta_auc_nested_selected_minus_baseline": item["mean_diff"],
                "ci95_lower": item.get("ci_lower"),
                "ci95_upper": item.get("ci_upper"),
                "p_value": item.get("p_value"),
                "p_value_holm_within_dataset": item.get("p_value_holm"),
                "nested_selected_auc_fold_mean": metrics.get("fold_level_mean"),
                "n_resamples": item.get("n_resamples"),
                "method": item.get("method"),
            })
    return rows


def build_audit() -> dict[str, Any]:
    datasets = {}
    for disease in DISEASE_CONFIGS:
        datasets[disease] = {
            "source_file": f"data/raw/{DISEASE_CONFIGS[disease]['raw_file']}",
            "source_sha256": _file_hash(f"data/raw/{DISEASE_CONFIGS[disease]['raw_file']}"),
            "legacy_v2": _clean_summary(disease, "legacy_v2"),
            "strict_v3": _clean_summary(disease, "strict_v3"),
        }
    quality = {
        "audit_version": "research_integrity_v3",
        "generated_from": "current project files; no model retraining performed by this audit",
        "dataset_cleaning": datasets,
        "cardio_raw_to_cleaned_comparison": _cardio_raw_cleaned_audit(),
        "nhanes_bp_validity": _nhanes_preclean_audit(),
        "baseline_comparisons": _baseline_summary(),
        "group_cv": json.loads((ROOT / "reports/experiments/group_cv/summary.json").read_text(encoding="utf-8")),
        "provenance_gap_table": "data/raw/PROVENANCE_GAP_TABLE.md",
        "result_status": {
            "model_metrics_and_conformal_artifacts": "LEGACY_V2_DATA_POLICY; unchanged",
            "strict_v3": "DATA-CLEANING SENSITIVITY ONLY; model scores NOT recalculated",
            "must_not_mix": "Không gộp số liệu strict_v3 với model_metrics/conformal V2 cho đến khi chạy lại đầy đủ CV, calibration, conformal và fairness.",
        },
    }
    return quality


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Data Integrity Audit — Revision V3",
        "",
        "> Báo cáo này phân biệt snapshot hiệu năng legacy_v2 với sensitivity audit strict_v3. "
        "Không có huấn luyện mô hình mới trong lần chạy audit này.",
        "",
        "## 1. So sánh chính sách làm sạch",
        "",
        "| Dataset | Legacy rows | Strict rows | Legacy duplicates | Strict duplicates | Positive rate legacy | Positive rate strict |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in audit["dataset_cleaning"].items():
        a, b = d["legacy_v2"], d["strict_v3"]
        lines.append(f"| {name} | {a['n_rows']:,} | {b['n_rows']:,} | {a['full_row_duplicates_after_clean']} | "
                     f"{b['full_row_duplicates_after_clean']} | {a['positive_rate']:.4f} | {b['positive_rate']:.4f} |")
    d = audit["dataset_cleaning"]["diabetes"]
    lines += [
        "", "## 2. Diabetes: giữ nguyên tuổi nguồn, tránh tạo trùng do clipping", "",
        f"Raw có {int(pd.read_csv(ROOT/'data/raw/diabetes_prediction_dataset.csv').age.lt(1).sum()):,} hàng tuổi <1 năm. "
        f"Sau legacy_v2, {d['legacy_v2']['n_rows']:,} hàng có {d['legacy_v2']['full_row_duplicates_after_clean']} hàng trùng do tuổi bị clip về 1; "
        f"strict_v3 giữ {d['strict_v3']['age_lt_1_count']:,} hàng tuổi <1 và còn {d['strict_v3']['full_row_duplicates_after_clean']} hàng trùng hoàn toàn.",
        "Không thể kết luận dữ liệu tuổi <1 là hợp lệ lâm sàng chỉ từ file; strict_v3 chọn không sửa giá trị nguồn và yêu cầu người nghiên cứu xác minh cohort/nhãn.",
        "", "## 3. NHANES-derived: giá trị huyết áp không dương", "",
        f"Trong tập complete-case legacy có {audit['nhanes_bp_validity']['nonpositive_dbp_in_legacy_model_eligible_rows']} hàng DBP không dương; "
        f"strict_v3 loại các hàng SBP/DBP không dương trước khi tạo nhãn, còn {audit['nhanes_bp_validity']['complete_case_after_bp_validity_filter']:,} hàng.",
        "Đây là endpoint do dự án suy ra từ phép đo một lần, không phải chẩn đoán lâm sàng. Kết quả hiệu năng legacy không được tự động gán cho strict_v3.",
        "", "## 4. Cardio: lịch sử raw → cleaned chưa thể tái lập hoàn toàn", "",
        f"Raw có {audit['cardio_raw_to_cleaned_comparison']['raw_rows']:,} dòng; tệp cleaned có {audit['cardio_raw_to_cleaned_comparison']['cleaned_rows']:,} dòng; "
        f"{audit['cardio_raw_to_cleaned_comparison']['ids_removed_before_current_pipeline']:,} ID không còn trong tệp cleaned. "
        f"Trong các ID chung, {audit['cardio_raw_to_cleaned_comparison']['exact_sbp_dbp_swaps']} cặp SBP/DBP bị hoán đổi và "
        f"{audit['cardio_raw_to_cleaned_comparison']['negative_systolic_values_changed_to_absolute_value']} giá trị SBP âm được chuyển sang trị tuyệt đối.",
        "Đối chiếu này mô tả thay đổi đo được, không khôi phục được lý do xử lý gốc. Cần script/notebook nguồn và quy tắc loại từng hàng.",
        "", "## 5. Model validation: baseline và Group CV", "",
        "Baseline được so sánh ghép cặp trên cùng (repeat, outer-fold); p-value Holm được hiệu chỉnh trong từng dataset. "
        "Nadeau–Bengio CI là xấp xỉ, không tương đương kiểm chứng trên cohort mới.",
        "",
        "| Dataset/Track | Baseline | ΔAUC (nested − baseline) | 95% CI | p Holm |",
        "|---|---|---:|---:|---:|",
    ]
    for r in audit["baseline_comparisons"]:
        if r["baseline"] == "AgeBMI_LR":
            lines.append(f"| {r['dataset_track']} | Age+BMI LR | {r['delta_auc_nested_selected_minus_baseline']:+.4f} | "
                         f"[{r['ci95_lower']:.4f}, {r['ci95_upper']:.4f}] | {r['p_value_holm_within_dataset']:.3g} |")
    lines += ["", "### Group CV theo hash vector đặc trưng", "",
              "| Dataset/Track | Overlap hàng test ở Stratified CV | Overlap ở Group CV | AUC Stratified | AUC Group | ΔAUC |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in audit["group_cv"]["results"]:
        lines.append(f"| {r['disease']}/{r['track']} | {r['stratified_kfold']['max_test_feature_overlap_rows']} | "
                     f"{r['stratified_group_kfold']['max_test_feature_overlap_rows']} | {r['stratified_kfold']['oof_auc']:.4f} | "
                     f"{r['stratified_group_kfold']['oof_auc']:.4f} | {r['delta_oof_auc_group_minus_std']:+.4f} |")
    lines += [
        "", "## 6. Trạng thái kết quả và điều không được suy diễn", "",
        "- Các bảng hiệu năng, conformal, fairness và robustness hiện lưu trong `reports/results/` được huấn luyện dưới `legacy_v2`.",
        "- `strict_v3` mới chỉ được dùng cho kiểm toán tác động của chính sách làm sạch; chưa chạy lại model selection, nested CV, calibration, conformal, fairness hoặc SHAP.",
        "- Vì vậy bản thảo chỉ báo cáo hiệu năng legacy như snapshot lịch sử có provenance nội bộ; tuyệt đối không gọi nó là hiệu năng của strict_v3.",
        "- Các thiếu hụt provenance Kaggle vẫn OPEN/PARTIAL; không được tự suy diễn uploader, license, cohort hay cách tạo nhãn.",
        "",
        "## 7. Nguồn dữ liệu nội bộ",
        "",
        "- `reports/results/model_metrics.json`",
        "- `reports/results/conformal_results.json`",
        "- `reports/experiments/group_cv/summary.json`",
        "- `reports/experiments/repeated_nested_cv/research/*/summary.json`",
        "- `data/raw/PROVENANCE_GAP_TABLE.md`",
        "- `reports/THREATS_TO_VALIDITY.md`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    audit = build_audit()
    (REPORT_DIR / "data_integrity_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "DATA_INTEGRITY_AUDIT.md").write_text(render_markdown(audit), encoding="utf-8")
    (REPORT_DIR / "cleaning_policy_manifest.json").write_text(json.dumps({
        "default_policy": "legacy_v2",
        "available_policies": {
            "legacy_v2": "Backward-compatible policy that generated stored model/conformal artifacts.",
            "strict_v3": "Preserves raw sub-year age for Diabetes; excludes nonpositive NHANES SBP/DBP before label derivation; applies post-transform deduplication."
        },
        "model_metrics_policy": "legacy_v2",
        "strict_v3_model_metrics_retrained": False,
        "run_repeated_nested_cv": "python src/repeated_nested_cv.py --disease <name> --mode research --track <full|screening> --cleaning-policy strict_v3",
        "run_split_conformal": "python src/split_conformal.py --disease <name> --track full --cleaning-policy strict_v3",
        "do_not_overwrite_legacy_artifacts": True,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {REPORT_DIR/'DATA_INTEGRITY_AUDIT.md'}")
    print(f"Wrote {REPORT_DIR/'data_integrity_audit.json'}")


if __name__ == "__main__":
    main()
