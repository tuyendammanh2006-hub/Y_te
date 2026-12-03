"""
validation.py — kiểm tra tính nhất quán của Single Source of Truth (revision V2).
  1. Mỗi bản ghi đủ trường bắt buộc; category hợp lệ.
  2. Artifact nguồn tồn tại và hash khớp ⇒ nếu không: STALE / MISSING.
  3. Không có kết quả QUICK mode trong current_official; current_official chỉ từ cấu hình COMPLETE.
  4. Quét tuyên bố vượt bằng chứng trong báo cáo/dashboard (cảnh báo).
  5. Đối chiếu số AUC "headline" trong báo cáo cũ với JSON (cảnh báo LEGACY_UNMATCHED).
Trả về dict {errors, warnings, stale}; CLI thoát mã 1 nếu có errors hoặc stale.
"""
import os
import re
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reporting.results_loader import (ROOT, RESULTS_DIR, REQUIRED_FIELDS, CATEGORIES, sha256, load_central, rel)

CLAIM_PATTERNS = [
    (r"đảm bảo\s+(độ phủ\s+)?(≈\s*)?90\s*%", "tuyên bố đảm bảo coverage 90%"),
    (r"clinical(ly)?[ -]validated|đã (được )?kiểm chứng lâm sàng", "tuyên bố kiểm chứng lâm sàng"),
    (r"SHAP[^.\n]{0,60}(chứng minh|nguyên nhân|nhân quả)", "SHAP diễn giải như nhân quả"),
    (r"(chắc chắn|đảm bảo) (sẽ )?giảm nguy cơ", "recourse/can thiệp đảm bảo giảm nguy cơ"),
    (r"prospective clinical validation", "prospective clinical validation"),
]
NEGATION = re.compile(r"(không|chưa|never|not|no |KHÔNG|Không)", re.I)
DOCS_TO_SCAN = ["README.md", "reports/final_report.md", "reports/project_evaluation.md", "reports/DEFENSE_READINESS.md",
                "reports/VERIFICATION_STATUS.md", "app/main.py"]


def check_records(central):
    errors, stale = [], []
    for r in central["model_metrics"]["records"]:
        miss = [k for k in REQUIRED_FIELDS if k not in r]
        if miss:
            errors.append(f"{r.get('result_id')}: thiếu trường {miss}")
        if r.get("category") not in CATEGORIES:
            errors.append(f"{r.get('result_id')}: category không hợp lệ")
        if r.get("category") == "current_official" and (r.get("mode") != "research"):
            errors.append(f"{r['result_id']}: current_official nhưng mode={r.get('mode')}")
    return errors, stale


def check_hashes(central):
    stale = []
    for path, h in central["experiment_manifest"]["source_artifacts"].items():
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            stale.append({"artifact": path, "reason": "MISSING"})
        elif sha256(full) != h:
            stale.append({"artifact": path, "reason": "STALE (hash khác lúc sinh results/)"})
    return stale


def check_official_not_quick(central):
    errs = []
    for e in central["experiment_manifest"]["experiments"]:
        if e.get("official") and e.get("mode") == "quick":
            errs.append(f"experiment official nhưng mode quick: {e}")
        if e.get("official") and e.get("status") not in ("COMPLETE",):
            errs.append(f"experiment official nhưng status={e.get('status')}: {e.get('dataset_id')}")
    return errs


def scan_claims():
    warns = []
    for d in DOCS_TO_SCAN:
        p = os.path.join(ROOT, d)
        if not os.path.exists(p):
            continue
        for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
            if "BEGIN AUTO-GENERATED" in line:
                continue
            for pat, why in CLAIM_PATTERNS:
                if re.search(pat, line, re.I) and not NEGATION.search(line):
                    warns.append({"file": d, "line": i, "claim": why, "text": line.strip()[:160]})
    return warns


def legacy_number_check(central):
    known = set()
    for r in central["model_metrics"]["records"]:
        if r["estimate"] is not None and "roc_auc" in r["metric"]:
            known.add(f"{r['estimate']:.4f}"); known.add(f"{r['estimate']:.3f}")
            known.add(f"{r['estimate']:.4f}".replace(".", ","))
            known.add(f"{r['estimate']:.3f}".replace(".", ","))
    out = []
    kw = re.compile(r"(cardio|diabetes|hypertension|nhanes|tăng huyết áp|tiểu đường)", re.I)
    num = re.compile(r"AUC[^0-9\n]{0,40}(0[.,]\d{3,4})", re.I)
    for d in ["README.md", "reports/VERIFICATION_STATUS.md", "reports/DEFENSE_READINESS.md", "reports/project_evaluation.md"]:
        p = os.path.join(ROOT, d)
        if not os.path.exists(p):
            continue
        inside = False
        for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
            if "BEGIN AUTO-GENERATED" in line:
                inside = True
            if "END AUTO-GENERATED" in line:
                inside = False
                continue
            if inside or not kw.search(line):
                continue
            for m in num.finditer(line):
                if m.group(1) not in known:
                    out.append({"file": d, "line": i, "value": m.group(1), "text": line.strip()[:140]})
    return out


def validate(out_dir=None):
    central = load_central(out_dir)
    errors, _ = check_records(central)
    errors += check_official_not_quick(central)
    stale = check_hashes(central)
    warnings = {"unsupported_claims": scan_claims(), "legacy_numbers_not_in_central_results": legacy_number_check(central)}
    rep = {"errors": errors, "stale": stale, "warnings": warnings,
           "n_records": len(central["model_metrics"]["records"]),
           "status": "PASS" if not errors and not stale else "FAIL"}
    return rep


if __name__ == "__main__":
    rep = validate()
    with open(os.path.join(RESULTS_DIR, "validation_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(rep["status"], "| errors:", len(rep["errors"]), "| stale:", len(rep["stale"]),
          "| claim warnings:", len(rep["warnings"]["unsupported_claims"]),
          "| legacy numbers unmatched:", len(rep["warnings"]["legacy_numbers_not_in_central_results"]))
    sys.exit(0 if rep["status"] == "PASS" else 1)
