"""Deep research-integrity audit for Y_te_v2 V4.

This script performs descriptive/source audits only. It does NOT train models,
relabel outcomes, or claim patient-level deduplication. Exact feature-profile
hashes are used only to measure repeated predictor vectors in the available
feature schema. Output is written to reports/revision_v5/ and never overwrites
legacy_v2 or strict_v3 model artifacts.
"""
from __future__ import annotations
import json, hashlib, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "revision_v5"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from data_pipeline import load_raw, clean, get_feature_frame, get_label, get_screening_features
from config import DISEASE_CONFIGS

JOBS = [
    ("cardio", "full"), ("cardio", "screening"),
    ("diabetes", "full"), ("diabetes", "screening"),
    ("hypertension", "full"), ("hypertension_nhanes", "full"),
]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def profile_audit(disease: str, track: str) -> dict:
    df = clean(disease, load_raw(disease), policy="strict_v3").reset_index(drop=True)
    sc = get_screening_features(disease) if track == "screening" else None
    if sc:
        X = get_feature_frame(disease, df, sc[0], sc[1]).copy()
        feature_names = list(sc[0]) + list(sc[1])
    else:
        X = get_feature_frame(disease, df).copy()
        feature_names = list(X.columns)
    y = get_label(disease, df).astype(int).reset_index(drop=True)
    # String normalization is deliberate and recorded: exact feature profile,
    # not approximate nearest-neighbour or person-identity matching.
    Xn = X.astype("string").fillna("<NA>")
    h = pd.util.hash_pandas_object(Xn, index=False).astype("uint64")
    g = pd.DataFrame({"hash": h, "y": y})
    counts = g.groupby("hash", sort=False).agg(n=("y", "size"), n_labels=("y", "nunique"))
    repeated = counts[counts.n > 1]
    mixed = counts[counts.n_labels > 1]
    return {
        "dataset": disease, "track": track, "n_rows": int(len(X)),
        "n_features": int(X.shape[1]), "features": feature_names,
        "positive_rate": float(y.mean()),
        "n_repeated_profile_groups": int(len(repeated)),
        "n_rows_in_repeated_profiles": int(repeated.n.sum()) if len(repeated) else 0,
        "n_extra_rows_beyond_one_per_profile": int((repeated.n - 1).sum()) if len(repeated) else 0,
        "share_rows_in_repeated_profiles": float(repeated.n.sum()/len(X)) if len(repeated) else 0.0,
        "n_mixed_label_profile_groups": int(len(mixed)),
        "n_rows_in_mixed_label_profile_groups": int(mixed.n.sum()) if len(mixed) else 0,
        "share_rows_in_mixed_label_profiles": float(mixed.n.sum()/len(X)) if len(mixed) else 0.0,
        "max_repeated_profile_size": int(repeated.n.max()) if len(repeated) else 1,
        "interpretation": "Repeated predictor profiles are not proven duplicate people. Groups with mixed labels show that the available feature schema does not uniquely determine the label; do not delete them blindly.",
    }

def main():
    profiles = [profile_audit(*j) for j in JOBS]
    # NHANES teaching-package resampling / repeated IDs
    nh = pd.read_csv(ROOT / "data/raw/nhanes_raw.csv")
    id_counts = nh["ID"].value_counts(dropna=False)
    adults = nh.loc[nh["Age"] >= 18]
    adult_counts = adults["ID"].value_counts(dropna=False)
    nhanes = {
        "file": "data/raw/nhanes_raw.csv", "rows": int(len(nh)), "columns": int(nh.shape[1]),
        "unique_ids": int(nh["ID"].nunique()), "repeated_id_groups": int((id_counts > 1).sum()),
        "extra_rows_from_repeated_ids": int(len(nh) - nh["ID"].nunique()),
        "maximum_id_multiplicity": int(id_counts.max()),
        "adult_rows_age_ge_18": int(len(adults)), "unique_adult_ids": int(adults["ID"].nunique()),
        "adult_rows_removed_by_keep_first_id": int(len(adults) - adults["ID"].nunique()),
        "adult_fraction_removed_by_keep_first_id": float((len(adults) - adults["ID"].nunique()) / len(adults)),
        "warning": "The source file is a 10,000-row teaching-package resample, not original CDC NHANES raw files. Deduplicating IDs changes multiplicities in this resampled file; neither keeping nor dropping copies reconstructs original survey weights/design.",
    }
    # Diabetes age cohort description from source CSV
    dia = pd.read_csv(ROOT / "data/raw/diabetes_prediction_dataset.csv")
    age_groups=[]
    for label, mask in [("age<1", dia.age < 1), ("age<18", dia.age < 18), ("age>=18", dia.age >= 18), ("age>=65", dia.age >= 65)]:
        d=dia.loc[mask]
        age_groups.append({"group":label,"n":int(len(d)),"positive_n":int(d.diabetes.sum()),
                           "positive_rate":float(d.diabetes.mean()) if len(d) else None,
                           "mean_age":float(d.age.mean()) if len(d) else None})
    diabetes_age={"source_rows":int(len(dia)),"age_groups":age_groups,
                  "warning":"These are descriptive strata of the supplied Kaggle file; they do not prove source age units, participant eligibility, or the original endpoint construction."}
    # Cardio raw vs cleaned lineage comparisons
    c_raw=pd.read_csv(ROOT/"data/raw/cardio_train.csv",sep=';')
    c_clean=pd.read_csv(ROOT/"data/raw/cardio_train_cleaned.csv")
    cardio={"raw_shape":list(c_raw.shape),"cleaned_shape":list(c_clean.shape),
            "raw_id_unique":int(c_raw.id.nunique()),"cleaned_id_unique":int(c_clean.id.nunique()),
            "raw_ids_absent_from_cleaned":int((~c_raw.id.isin(c_clean.id)).sum())}
    common=c_raw.merge(c_clean,on="id",suffixes=("_raw","_clean"))
    if {"ap_hi_raw","ap_lo_raw","ap_hi_clean","ap_lo_clean"}.issubset(common.columns):
        cardio["bp_pairs_swapped_in_cleaned"] = int(((common.ap_hi_raw < common.ap_lo_raw) & (common.ap_hi_clean == common.ap_lo_raw) & (common.ap_lo_clean == common.ap_hi_raw)).sum())
        cardio["negative_raw_sbp_made_positive"] = int(((common.ap_hi_raw < 0) & (common.ap_hi_clean == common.ap_hi_raw.abs())).sum())
    # Experiment manifest environment drift
    manifest=json.load(open(ROOT/"reports/results/experiment_manifest.json",encoding="utf-8"))
    repeated=[e for e in manifest.get("experiments",[]) if e.get("experiment_id")=="repeated_nested_cv_research"]
    envs={json.dumps(e.get("environment",{}),sort_keys=True) for e in repeated}
    env_summary=[]
    for e in repeated:
        env_summary.append({"dataset_id":e.get("dataset_id"),"track":e.get("track"),"status":e.get("status"),"repeats_completed":e.get("repeats_completed"),"repeats_planned":e.get("repeats_planned"),"environment":e.get("environment",{})})
    # Current legacy model AUC/baseline values
    model_results=[]
    for d,t in JOBS:
        name=d if t=="full" else d+"_screening"
        p=ROOT/f"reports/experiments/repeated_nested_cv/research/{name}/summary.json"
        s=json.load(open(p,encoding="utf-8"))
        auc=s["nested_selected_model_metrics"]["roc_auc"]
        base=next((x for x in s.get("nested_selected_vs_simple_baselines",[]) if x.get("model_b")=="AgeBMI_LR"),None)
        model_results.append({"dataset_track":name,"n":s.get("configuration",{}).get("n"),
                              "roc_auc":auc.get("fold_level_mean"),"ci95":[auc.get("corrected_ci_lower"),auc.get("corrected_ci_upper")],
                              "average_precision":s["nested_selected_model_metrics"].get("average_precision",{}).get("fold_level_mean"),
                              "brier":s["nested_selected_model_metrics"].get("brier",{}).get("fold_level_mean"),
                              "ece":s["nested_selected_model_metrics"].get("ece",{}).get("fold_level_mean"),
                              "delta_auc_vs_age_bmi":base.get("mean_diff") if base else None,
                              "delta_ci95":[base.get("ci_lower"),base.get("ci_upper")] if base else None,
                              "p_holm":base.get("p_value_holm") if base else None,
                              "cleaning_policy":"legacy_v2"})
    # Separate timestamps for different analysis streams
    stream_files={
        "calibration_extended": list((ROOT/"reports/experiments/calibration_extended").glob("*.json")),
        "fairness_extended": list((ROOT/"reports/experiments/fairness_extended").glob("*.json")),
        "robustness_extended": list((ROOT/"reports/experiments/robustness_extended").glob("*.json")),
        "split_conformal": list((ROOT/"reports/experiments/split_conformal").glob("*_split_conformal.json")),
        "repeated_nested_cv": list((ROOT/"reports/experiments/repeated_nested_cv/research").glob("*/summary.json")),
    }
    stream_dates={}
    for stream, paths in stream_files.items():
        stamps=[]
        for p in paths:
            try:
                obj=json.load(open(p,encoding="utf-8"))
                ts=obj.get("timestamp_utc")
                if ts: stamps.append(ts)
            except Exception: pass
        stream_dates[stream]={"files":len(paths),"timestamps_utc":sorted(set(stamps))}
    payload={
        "audit_version":"deep_research_audit_v4",
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "project_root":"Y_te_v2",
        "scope":"Descriptive data/provenance/experiment audit only; no model was retrained.",
        "feature_profile_audit_strict_v3":profiles,
        "nhanes_resampling_and_id_audit":nhanes,
        "diabetes_age_cohort_audit":diabetes_age,
        "cardio_raw_cleaned_lineage_audit":cardio,
        "repeated_nested_cv_model_results_legacy_v2":model_results,
        "repeated_nested_cv_environments":env_summary,
        "n_distinct_repeated_cv_environments":len(envs),
        "analysis_stream_timestamps":stream_dates,
    }
    (OUT/"deep_research_audit_v4.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# Deep Research Integrity Audit — V4","",f"> Tạo lúc UTC: {payload['generated_utc']}","> Đây là kiểm toán mô tả dữ liệu và artifact; không huấn luyện mô hình và không xác nhận ngoại kiểm.","",
           "## 1. Trùng vector đặc trưng và nhãn trái ngược (strict_v3)","",
           "Trùng vector không chứng minh cùng một người. Nhóm có nhãn trái ngược là profile không xác định duy nhất nhãn trong schema hiện có; không được xóa hàng chỉ để tăng AUC.","",
           "| Bộ dữ liệu/track | N | % hàng thuộc profile lặp | Số nhóm lặp | Nhóm có nhãn trái ngược | % hàng trong nhóm nhãn trái ngược | Kích thước nhóm lớn nhất |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for x in profiles:
        lines.append(f"| {x['dataset']}/{x['track']} | {x['n_rows']:,} | {100*x['share_rows_in_repeated_profiles']:.2f}% | {x['n_repeated_profile_groups']:,} | {x['n_mixed_label_profile_groups']:,} | {100*x['share_rows_in_mixed_label_profiles']:.2f}% | {x['max_repeated_profile_size']} |")
    lines += ["","## 2. NHANES package resampling và ID","",
              f"Tệp có {nhanes['rows']:,} hàng, {nhanes['unique_ids']:,} ID duy nhất; {nhanes['repeated_id_groups']:,} nhóm ID lặp và {nhanes['extra_rows_from_repeated_ids']:,} bản sao vượt quá một hàng/ID. Trong nhóm tuổi ≥18: {nhanes['adult_rows_age_ge_18']:,} hàng, {nhanes['unique_adult_ids']:,} ID; giữ một ID làm mất {nhanes['adult_rows_removed_by_keep_first_id']:,} hàng ({100*nhanes['adult_fraction_removed_by_keep_first_id']:.2f}%). Dữ liệu là bản resample giảng dạy, không phải tệp CDC nguyên bản; không thể khôi phục trọng số/thiết kế khảo sát bằng thao tác dedup.","",
              "## 3. Diabetes: phân tầng tuổi mô tả","","| Nhóm | N | Ca dương | Tỷ lệ dương | Tuổi TB |","|---|---:|---:|---:|---:|"]
    for x in age_groups:
        lines.append(f"| {x['group']} | {x['n']:,} | {x['positive_n']:,} | {100*x['positive_rate']:.2f}% | {x['mean_age']:.2f} |")
    lines += ["","Đây chỉ là mô tả file nguồn. Cần xác minh ý nghĩa tuổi, quy tắc nhãn và quần thể đích; không tự loại hoặc ép tuổi nếu không có protocol.","",
              "## 4. Cardio: raw-to-cleaned lineage","",
              f"Raw {cardio['raw_shape'][0]:,}×{cardio['raw_shape'][1]}, cleaned {cardio['cleaned_shape'][0]:,}×{cardio['cleaned_shape'][1]}; {cardio['raw_ids_absent_from_cleaned']:,} ID raw không còn trong cleaned. Trong ID ghép được, phát hiện {cardio.get('bp_pairs_swapped_in_cleaned','NA')} cặp huyết áp bị đảo và {cardio.get('negative_raw_sbp_made_positive','NA')} SBP âm chuyển sang trị tuyệt đối. Chưa có script provenance đủ để xác minh lý do; nên tái tạo cleaned file từ raw với quy tắc công khai.","",
              "## 5. Tách biệt các luồng artifact","",
              "Các bảng nested CV, calibration, fairness, robustness và conformal không cùng thời điểm/cùng chiến lược chia mẫu. Không gộp chúng như thể chúng phát sinh từ cùng một mô hình khóa. Cần tái tạo downstream metrics trên outer-OOF hoặc locked test cùng một strict artifact version.","",
              "| Luồng | Số tệp | Timestamp UTC trong artifact |","|---|---:|---|"]
    for k,v in stream_dates.items(): lines.append(f"| {k} | {v['files']} | {', '.join(v['timestamps_utc']) or 'không ghi'} |")
    lines += ["","## 6. Khác biệt môi trường Nested CV","",
              f"Có {len(envs)} môi trường Python/scientific stack khác nhau trong sáu cấu hình repeated nested CV. Cardio Screening là cấu hình chạy Windows/Python 3.12.7; các cấu hình còn lại chạy Linux/Python 3.12.3 với phiên bản NumPy, pandas, sklearn, SciPy và XGBoost khác. Không nên tuyên bố hoàn toàn tái lập cho một giao thức chạy đa cấu hình trước khi hợp nhất môi trường và chạy lại.","",
              "## 7. Các kết quả hiện tại vẫn là legacy_v2","",
              "| Dataset/track | AUC | 95% CI | ΔAUC vs Age+BMI LR | 95% CI Δ | p Holm |","|---|---:|---:|---:|---:|---:|"]
    for x in model_results:
        ci=x['ci95']; dci=x['delta_ci95']
        lines.append(f"| {x['dataset_track']} | {x['roc_auc']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {x['delta_auc_vs_age_bmi']:+.4f} | [{dci[0]:+.4f}, {dci[1]:+.4f}] | {x['p_holm']:.3g} |")
    lines += ["","## 8. Điều chưa được thực hiện","",
              "- Chưa chạy group-aware nested CV trong đó cả inner model selection và outer evaluation đều giữ nguyên nhóm exact feature profile.",
              "- Chưa có participant/family/household/clinic ID đã xác minh để thực hiện patient-level group split.",
              "- Chưa huấn luyện lại sáu cấu hình theo strict_v3; toàn bộ model metrics trong bảng trên dùng legacy_v2.",
              "- Chưa sử dụng NHANES original CDC cycle files với survey weights/strata/PSU; không có independent clinical cohort cùng endpoint.",
              "- Chưa xác minh provenance/label-generation/license cho ba nguồn Kaggle.",
              "- Chưa đánh giá prospective clinical utility với bác sĩ/người bệnh.","",
              "## 9. Hướng xử lý bắt buộc trước khi nộp","",
              "1. Đóng băng câu hỏi dự báo, thời điểm dự báo, endpoint, quần thể đích và danh sách biến có thể có ở thời điểm đó.",
              "2. Tái tạo Cardio cleaned từ raw bằng script công khai; xác minh Diabetes age/endpoint; xác minh nguồn/nhãn Hypertension Kaggle hoặc giữ như negative case study.",
              "3. Thay NHANES package teaching resample bằng original CDC files; ghép DEMO/BPX/BMX/lab theo SEQN; dùng đúng weights, SDMVSTRA, SDMVPSU và phương pháp survey-aware. Nếu không làm được, bỏ NHANES khỏi claims ngoại kiểm/dân số.",
              "4. Chạy repeated nested CV với StratifiedGroupKFold ở cả inner và outer như sensitivity analysis cho repeated feature profiles; nếu có patient ID, ưu tiên group theo person/household/clinic. Không xóa profile lặp có label khác nhau.",
              "5. Tập trung đánh giá calibration-in-the-large, slope, calibration curves + CI, Brier và decision curve trên test chưa dùng để chọn mô hình; không tối ưu threshold ở test.",
              "6. Rerun fairness với subgroup N/event N/prevalence, calibration and utility, bootstrap resampling phù hợp; không sử dụng parity như tiêu chí công bằng duy nhất.",
              "7. Rerun conformal trên đúng strict model/score, báo marginal coverage và set size; kiểm tra subgroup coverage chỉ khi cỡ mẫu đủ; không suy ra conditional guarantees.",
              "8. Khóa môi trường (lock file/container), source hashes, seeds, git commit, split IDs, model-selection procedure; full test suite trong một môi trường.",
              "9. Xin thẩm định độc lập hai người theo PROBAST+AI; hoàn thành TRIPOD+AI checklist. Nếu nghiên cứu vẫn là retrospective dataset methods study, không tự nhận là diagnostic accuracy clinical study theo STARD-AI.","",
              "## 10. Nguồn artifact nội bộ","",
              "Các giá trị được dựng trực tiếp từ `data/raw/*.csv`, `src/data_pipeline.py`, `reports/results/experiment_manifest.json`, `reports/experiments/repeated_nested_cv/research/*/summary.json` và các thư mục artifact liên quan. JSON kèm theo ghi đầy đủ con số máy đọc được."]
    (OUT/"DEEP_RESEARCH_AUDIT_V4.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Wrote {OUT/'deep_research_audit_v4.json'}")
    print(f"Wrote {OUT/'DEEP_RESEARCH_AUDIT_V4.md'}")

if __name__ == "__main__": main()
