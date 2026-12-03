#!/usr/bin/env python3
"""Khôi phục provenance NHANES 2009-2012 từ XPT gốc của CDC/NCHS và bổ sung BPQ.

Việc script làm (không suy đoán, mọi bước đều ghi vào manifest):
  1. Tải (hoặc đọc từ --xpt-dir) DEMO, BMX, BPX, BPQ của hai chu kỳ F (2009-2010) và G (2011-2012);
     ghi URL, thời điểm truy cập, kích thước, SHA-256 từng file vào XPT_MANIFEST.json.
  2. Đọc XPT, đối chiếu từng cột chung với data/raw/nhanes_cdc_2009_2012.csv theo SEQN
     (số hàng khớp, cột lệch, giá trị lệch) -> XPT_RECONCILIATION.json.
  3. Nối BPQ020/BPQ030/BPQ040A/BPQ050A theo SEQN -> data/raw/nhanes_cdc_2009_2012_bpq.csv.
  4. Tính độ nhạy endpoint (measured, tự khai chẩn đoán, đang dùng thuốc, tổ hợp) với trọng số WTMEC4YR
     và Taylor linearization -> NHANES_BPQ_ENDPOINT_SENSITIVITY.csv.

Chạy: python scripts/restore_nhanes_xpt_bpq.py --download      (cần truy cập wwwn.cdc.gov)
      python scripts/restore_nhanes_xpt_bpq.py --xpt-dir DIR   (DIR chứa DEMO_F.xpt, BPQ_G.xpt, ...)
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, json, sys, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
CYCLES = {"2009-2010": ("F", "2009", 6), "2011-2012": ("G", "2011", 7)}
COMPONENTS = ["DEMO", "BMX", "BPX", "BPQ"]
BPQ_VARS = ["BPQ020", "BPQ030", "BPQ040A", "BPQ050A"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(dest: Path, year: str, name: str) -> dict:
    url = BASE.format(year=year, name=name)
    req = urllib.request.Request(url, headers={"User-Agent": "Y_te research provenance script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read(); headers = {k: v for k, v in r.getheaders()}
    dest.write_bytes(data)
    return {"url": url, "accessed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "http_last_modified": headers.get("Last-Modified"), "http_content_length": headers.get("Content-Length")}


def read_xpt(path: Path) -> pd.DataFrame:
    try:
        d = pd.read_sas(path, format="xport")  # CDC phát hành XPT dạng SAS Transport v5
    except ValueError:
        import pyreadstat
        d, _ = pyreadstat.read_xport(str(path))
    d.columns = [c.strip() for c in d.columns]
    d["SEQN"] = d["SEQN"].astype("int64")
    return d


def reconcile(csv: pd.DataFrame, xpt: pd.DataFrame, component: str, cycle: str) -> dict:
    sub = csv[csv["Cycle"].astype(str) == cycle].set_index("SEQN")
    x = xpt.set_index("SEQN")
    ids = sub.index.intersection(x.index)
    out = {"component": component, "cycle": cycle, "csv_rows_in_cycle": int(len(sub)), "xpt_rows": int(len(x)),
           "matched_seqn": int(len(ids)), "csv_seqn_not_in_xpt": int(len(sub.index.difference(x.index))),
           "xpt_seqn_not_in_csv": int(len(x.index.difference(sub.index))), "columns_compared": 0, "mismatched_columns": {}}
    for c in [c for c in x.columns if c in sub.columns and c != "SEQN"]:
        a = pd.to_numeric(sub.loc[ids, c], errors="coerce"); b = pd.to_numeric(x.loc[ids, c], errors="coerce")
        both_nan = a.isna() & b.isna()
        diff = ~(both_nan | np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=False))
        out["columns_compared"] += 1
        if diff.any():
            out["mismatched_columns"][c] = int(diff.sum())
    # SEQN có trong CSV nhưng không có trong XPT là bình thường với thành phần khám (BMX/BPX) nếu CSV được nối từ DEMO:
    # người chỉ phỏng vấn không có bản ghi khám. Chỉ coi là bất nhất khi các SEQN đó lại có GIÁ TRỊ ở các cột của thành phần.
    shared = [c for c in x.columns if c in sub.columns and c != "SEQN"]
    missing_ids = sub.index.difference(x.index)
    out["csv_unmatched_with_nonmissing_values"] = int(sub.loc[missing_ids, shared].notna().any(axis=1).sum()) if len(missing_ids) and shared else 0
    out["csv_unmatched_all_missing_as_expected"] = bool(out["csv_unmatched_with_nonmissing_values"] == 0)
    out["fully_consistent"] = bool(out["csv_unmatched_with_nonmissing_values"] == 0 and not out["mismatched_columns"])
    return out


def endpoint_sensitivity(cohort: pd.DataFrame, bpq: pd.DataFrame) -> pd.DataFrame:
    """cohort: bảng đã clean strict_v3 (có SEQN, _label, WTMEC4YR, SDMVSTRA, SDMVPSU)."""
    from audit_nhanes_cdc import survey_ratio_taylor
    d = cohort.merge(bpq[["SEQN"] + [v for v in BPQ_VARS if v in bpq.columns]], on="SEQN", how="left")
    told = (d.get("BPQ020") == 1); med = (d.get("BPQ050A") == 1)
    answered = d.get("BPQ020").isin([1, 2]) if "BPQ020" in d else pd.Series(False, index=d.index)
    meas = d["_label"].astype(int) == 1
    variants = {
        "A_measured_elevated_single_exam (primary)": (meas, pd.Series(True, index=d.index)),
        "B_self_reported_told_hypertension_BPQ020": (told, answered),
        "C_current_antihypertensive_medication_BPQ050A": (med, answered),
        "D_measured_elevated_OR_on_medication": (meas | med, answered),
        "E_measured_elevated_OR_told_hypertension": (meas | told, answered),
    }
    rows = []
    for name, (y, dom) in variants.items():
        dom = dom.fillna(False).astype(bool)
        r = survey_ratio_taylor(d, dom, y.fillna(False).astype(float))
        rows.append({"variant": name, "n_domain": int(dom.sum()), "events_unweighted": int((y & dom).sum()),
                     "prevalence_unweighted": float((y & dom).sum() / max(dom.sum(), 1)),
                     "prevalence_weighted_WTMEC4YR": r["estimate"], "ci95_lower": r["ci95_lower"], "ci95_upper": r["ci95_upper"],
                     "df": r["df"], "note": "Taylor linearization; BPQ domain = adults with a valid BPQ020 answer"})
    sub = d[answered.fillna(False)]
    ct = pd.crosstab(sub["_label"].astype(int), (sub["BPQ020"] == 1).astype(int))
    rows.append({"variant": "crosstab_measured_vs_told (JSON keys: outer=told 0/1, inner=measured 0/1)", "n_domain": int(len(sub)),
                 "note": json.dumps(ct.to_dict())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--download", action="store_true"); g.add_argument("--xpt-dir")
    ap.add_argument("--raw-dir", default=str(ROOT / "data/raw")); ap.add_argument("--out-dir", default=str(ROOT / "reports/revision_v6_execution"))
    a = ap.parse_args(argv)
    raw = Path(a.raw_dir); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    xdir = raw / "nhanes_xpt" if a.download else Path(a.xpt_dir); xdir.mkdir(parents=True, exist_ok=True)
    csv = pd.read_csv(raw / "nhanes_cdc_2009_2012.csv", low_memory=False)
    manifest, recon, bpq_parts = [], [], []
    for cycle, (suffix, year, _) in CYCLES.items():
        for comp in COMPONENTS:
            name = f"{comp}_{suffix}"; path = xdir / f"{name}.xpt"
            meta = {"component": comp, "cycle": cycle, "file": path.name}
            if a.download and not path.exists():
                meta.update(download(path, year, name))
            if not path.exists():
                raise SystemExit(f"Thiếu {path}; không thể khẳng định provenance. Không điền giá trị thay thế.")
            meta.update({"bytes": path.stat().st_size, "sha256": sha256(path)})
            manifest.append(meta); x = read_xpt(path)
            if comp == "BPQ":
                keep = ["SEQN"] + [v for v in BPQ_VARS if v in x.columns]
                missing = [v for v in BPQ_VARS if v not in x.columns]
                if missing:
                    meta["missing_bpq_variables"] = missing
                part = x[keep].copy(); part["Cycle"] = cycle; bpq_parts.append(part)
            else:
                recon.append(reconcile(csv, x, comp, cycle))
    bpq = pd.concat(bpq_parts, ignore_index=True)
    bpq.to_csv(raw / "nhanes_cdc_2009_2012_bpq.csv", index=False)
    (raw / "XPT_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "XPT_RECONCILIATION.json").write_text(json.dumps(recon, indent=1, ensure_ascii=False), encoding="utf-8")
    from data_pipeline import load_raw, clean
    cohort = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), "strict_v3")
    sens = endpoint_sensitivity(cohort, bpq); sens.to_csv(out / "NHANES_BPQ_ENDPOINT_SENSITIVITY.csv", index=False)
    print(json.dumps({"files": len(manifest), "all_components_consistent_with_csv": all(r["fully_consistent"] for r in recon),
                      "bpq_rows": int(len(bpq))}, indent=1))


if __name__ == "__main__":
    main()
