"""Sinh data/raw/provenance_registry.json: trường đo được (SHA256, hàng/cột, nhãn, cỡ mẫu sau làm sạch)
được TÍNH từ file; trường không đo được (URL, uploader, license, snapshot, ngày truy cập) được đánh dấu
'UNVERIFIED SOURCE METADATA' — không suy đoán từ tên file. Chạy: python src/revision_tools/build_provenance.py"""
import os, sys, json, hashlib, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from config import DISEASE_CONFIGS, RAW_DIR
from data_pipeline import load_raw, clean

UNV = "UNVERIFIED SOURCE METADATA"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def info(path, sep=","):
    df = pd.read_csv(path, sep=sep)
    return df, {"file": os.path.relpath(path, ROOT).replace(os.sep, "/"), "sha256": sha(path),
                "bytes": os.path.getsize(path), "rows": int(len(df)), "columns": int(df.shape[1]),
                "delimiter": sep}


def main():
    reg = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "policy": "Trường 'UNVERIFIED SOURCE METADATA' = chưa truy xuất được bằng chứng từ hồ sơ tải gốc; KHÔNG suy đoán.",
           "datasets": {}}
    # ---- Cardio ----
    raw, rinfo = info(os.path.join(RAW_DIR, "cardio_train.csv"), ";")
    cl, cinfo = info(os.path.join(RAW_DIR, "cardio_train_cleaned.csv"))
    m = raw.merge(cl, on="id", suffixes=("_r", "_c"))
    swapped = int(((m.ap_hi_r == m.ap_lo_c) & (m.ap_lo_r == m.ap_hi_c) & (m.ap_hi_r != m.ap_hi_c)).sum())
    neg_fixed = int(((m.ap_hi_r < 0) & (m.ap_hi_c == -m.ap_hi_r)).sum() + ((m.ap_lo_r < 0) & (m.ap_lo_c == -m.ap_lo_r)).sum())
    final = clean("cardio", load_raw("cardio"))
    reg["datasets"]["cardio"] = {
        "dataset_title": UNV, "original_url": UNV, "uploader_or_organization": UNV, "version_or_snapshot": UNV,
        "access_date": UNV, "license": UNV,
        "candidate_source_unverified": {
            "note": ("Một tài liệu bên thứ ba (RPubs) trích dẫn URL https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset "
                     "cho tệp 'cardio_train.csv' (70000 bản ghi, 13 thuộc tính, dấu phân cách ';'), khớp cấu trúc với tệp cục bộ. "
                     "Chưa đối chiếu được với trang Kaggle gốc, version, license hay hash ⇒ chỉ là ỨNG VIÊN, không phải provenance đã xác minh."),
            "match_basis": "schema + số hàng + delimiter", "verified": False},
        "original_file": rinfo, "analysis_file": cinfo,
        "target_definition": "cột 'cardio' (0/1); định nghĩa lâm sàng của nhãn KHÔNG được ghi trong repo",
        "inclusion_criteria": UNV, "exclusion_criteria_original_to_cleaned": (
            f"Tệp cleaned bỏ {rinfo['rows'] - cinfo['rows']} hàng so với bản gốc; quy tắc lọc KHÔNG được ghi lại trong repo. "
            f"Ngoài ra {swapped} hàng có ap_hi/ap_lo bị HOÁN ĐỔI lại và {neg_fixed} giá trị huyết áp âm bị đổi dấu "
            "(sửa giá trị, không chỉ lọc hàng) — đo trực tiếp bằng đối chiếu id raw↔cleaned."),
        "cleaning_steps_in_code": "data_pipeline.clean(): bỏ id, drop_duplicates, lọc sinh lý (ap, height, weight), ap_hi>=ap_lo",
        "n_after_pipeline_clean": int(len(final)), "positive_rate_after_clean": float(final["_label"].mean()),
        "provenance_status": "PARTIAL: đo được hash/kích thước/lineage raw→cleaned; nguồn gốc & license chưa xác minh",
    }
    # ---- Diabetes ----
    d, dinfo = info(os.path.join(RAW_DIR, "diabetes_prediction_dataset.csv"))
    fin = clean("diabetes", load_raw("diabetes"))
    reg["datasets"]["diabetes"] = {
        "dataset_title": UNV, "original_url": UNV, "uploader_or_organization": UNV, "version_or_snapshot": UNV,
        "access_date": UNV, "license": UNV, "original_file": dinfo,
        "target_definition": "cột 'diabetes' (0/1); quy tắc tạo nhãn không được ghi; HbA1c_level và blood_glucose_level là biến gần định nghĩa nhãn",
        "inclusion_criteria": UNV, "exclusion_criteria": "code: bỏ gender=='Other'; clip age>=1; drop_duplicates",
        "duplicate_rows_in_raw": int(d.duplicated().sum()), "n_after_pipeline_clean": int(len(fin)),
        "positive_rate_after_clean": float(fin["_label"].mean()),
        "provenance_status": "UNVERIFIED SOURCE METADATA (chỉ có hash/kích thước đo được)"}
    # ---- Hypertension Kaggle ----
    h, hinfo = info(os.path.join(RAW_DIR, "hypertension_dataset.csv"))
    fin = clean("hypertension", load_raw("hypertension"))
    reg["datasets"]["hypertension"] = {
        "dataset_title": UNV, "original_url": UNV, "uploader_or_organization": UNV, "version_or_snapshot": UNV,
        "access_date": UNV, "license": UNV, "original_file": hinfo,
        "target_definition": "cột 'Hypertension' (High/Low); quy tắc tạo nhãn không được ghi",
        "inclusion_criteria": UNV, "exclusion_criteria": "code: drop_duplicates (0 hàng trùng)",
        "n_after_pipeline_clean": int(len(fin)), "positive_rate_after_clean": float(fin["_label"].mean()),
        "provenance_status": "UNVERIFIED SOURCE METADATA; nguồn tạo dữ liệu (thực/tổng hợp) KHÔNG xác minh được từ repo"}
    # ---- NHANES (legacy R-package resample) ----
    n, ninfo = info(os.path.join(RAW_DIR, "nhanes_raw.csv"))
    fin = clean("hypertension_nhanes", load_raw("hypertension_nhanes"))
    reg["datasets"]["hypertension_nhanes"] = {
        "dataset_title": "NHANES (R package 'NHANES', bản sao GTPB/PSLS20)",
        "original_url": "https://raw.githubusercontent.com/GTPB/PSLS20/master/data/NHANES.csv (ghi trong NHANES_SOURCE.md, chưa kiểm tra lại trực tiếp)",
        "uploader_or_organization": "CDC/NCHS (dữ liệu gốc); Pruim, Horton, Kaplan (R package); GTPB (bản sao)",
        "version_or_snapshot": "Chu kỳ NHANES 2009-2010 và 2011-2012 (theo NHANES_SOURCE.md); phiên bản package: UNVERIFIED",
        "access_date": UNV, "license": UNV, "original_file": ninfo,
        "target_definition": "Hypertension = (BPSysAve>=130) OR (BPDiaAve>=80) (ACC/AHA 2017) — nhãn do dự án tự dẫn xuất, không phải chẩn đoán lâm sàng",
        "inclusion_criteria": "Age>=18; có BPSysAve và BPDiaAve; complete-case trên đặc trưng mô hình",
        "exclusion_criteria": "ID trùng (giữ bản đầu); thiếu BP; thiếu đặc trưng mô hình",
        "n_after_pipeline_clean": int(len(fin)), "positive_rate_after_clean": float(fin["_label"].mean()),
        "provenance_status": "DEPRECATED: archived R-package educational resample; do not use as primary NHANES research source."}
    # ---- NHANES CDC 2009-2012 ----
    cdc_path = os.path.join(RAW_DIR, "nhanes_cdc_2009_2012.csv")
    if os.path.exists(cdc_path):
        _, cdc_info = info(cdc_path)
        fin_cdc_leg = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), policy="legacy_v2")
        fin_cdc_str = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), policy="strict_v3")
        xpt_man_path = os.path.join(RAW_DIR, "XPT_MANIFEST.json")
        xpt_rec_path = os.path.join(ROOT, "reports", "revision_v6_execution", "XPT_RECONCILIATION.json")
        xpt_manifest = json.load(open(xpt_man_path, encoding="utf-8")) if os.path.exists(xpt_man_path) else None
        xpt_recon = json.load(open(xpt_rec_path, encoding="utf-8")) if os.path.exists(xpt_rec_path) else None
        all_ok = bool(xpt_recon and all(r.get("fully_consistent") for r in xpt_recon))
        reg["datasets"]["hypertension_nhanes_cdc"] = {
            "dataset_title": "User-supplied merged CDC/NCHS NHANES 2009-2012 extract (reconciled with CDC XPT)",
            "original_component_files": [m["file"] for m in xpt_manifest] if xpt_manifest else [
                "DEMO_F.xpt", "DEMO_G.xpt", "BPX_F.xpt", "BPX_G.xpt", "BMX_F.xpt", "BMX_G.xpt", "BPQ_F.xpt", "BPQ_G.xpt"
            ],
            "xpt_manifest_file": "data/raw/XPT_MANIFEST.json" if xpt_manifest else None,
            "xpt_reconciliation_file": "reports/revision_v6_execution/XPT_RECONCILIATION.json" if xpt_recon else None,
            "xpt_all_components_consistent": all_ok,
            "bpq_supplement_file": "data/raw/nhanes_cdc_2009_2012_bpq.csv" if os.path.exists(os.path.join(RAW_DIR, "nhanes_cdc_2009_2012_bpq.csv")) else None,
            "original_url": "https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2009",
            "uploader_or_organization": "CDC/NCHS data; merged CSV and component XPTs reconciled by SEQN",
            "cycles": ["2009-2010", "2011-2012"],
            "original_file": cdc_info,
            "target_definition": "mean(valid BPXSY1-4)>=130 OR mean(valid BPXDI1-4)>=80; >=1 reading (legacy_v2), >=2 readings (strict_v3); single-exam elevated BP, not confirmed diagnosis",
            "weights": "WTMEC4YR = 0.5 * WTMEC2YR for 2009-2012; use SDMVSTRA and SDMVPSU for variance",
            "participant_id": "SEQN (unique within supplied 2009-2012 extract)",
            "n_after_pipeline_clean": int(len(fin_cdc_leg)),
            "positive_rate_after_clean": float(fin_cdc_leg["_label"].mean()),
            "n_after_pipeline_clean_strict_v3": int(len(fin_cdc_str)),
            "positive_rate_after_clean_strict_v3": float(fin_cdc_str["_label"].mean()),
            "provenance_status": (
                "VERIFIED_XPT_RECONCILED: 8 CDC component XPTs (DEMO/BMX/BPX/BPQ) hashed in XPT_MANIFEST.json; "
                "DEMO/BMX/BPX reconciled 100% by SEQN (0 column mismatches); BPQ merged for endpoint sensitivity."
                if (xpt_manifest and all_ok) else
                "PARTIAL: file structure, cycle coding, participant IDs and weights checked against official CDC documentation; original XPT hashes/merge lineage remain open"
            ),
        }
    out = os.path.join(RAW_DIR, "provenance_registry.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=1)
    print("wrote", out)
    print(json.dumps({k: v.get("n_after_pipeline_clean") for k, v in reg["datasets"].items()}))
    print("cardio swapped:", swapped, "neg fixed:", neg_fixed)


if __name__ == "__main__":
    main()
