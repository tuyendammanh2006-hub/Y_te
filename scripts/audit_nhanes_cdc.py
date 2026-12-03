#!/usr/bin/env python3
"""Audit a user-supplied merged NHANES 2009-2012 CDC extract.

The weighted prevalence CI is a first-order Taylor linearization using
WTMEC4YR, SDMVSTRA and SDMVPSU. Model-performance metrics on a random held-out
subset are NOT population-representative survey estimates.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nhanes_cdc_2009_2012.csv"
OUT = ROOT / "reports/revision_v5_execution"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def survey_ratio_taylor(df: pd.DataFrame, domain: pd.Series, outcome: pd.Series,
                        weight_col="WTMEC4YR", strata_col="SDMVSTRA", psu_col="SDMVPSU"):
    """Taylor-linearized ratio estimate with domain indicators retained in all PSUs."""
    w = pd.to_numeric(df[weight_col], errors="coerce").fillna(0).to_numpy(float)
    dom = np.asarray(domain, dtype=bool)
    y = np.asarray(outcome, dtype=float)
    den = float(np.sum(w * dom))
    if den <= 0:
        raise ValueError("Weighted domain denominator is zero")
    theta = float(np.sum(w * dom * y) / den)
    lin = pd.DataFrame({strata_col: df[strata_col].to_numpy(), psu_col: df[psu_col].to_numpy(),
                        "z": w * dom * (y - theta) / den})
    psu = lin.groupby([strata_col, psu_col], dropna=False, as_index=False).z.sum()
    psu["stratum_mean"] = psu.groupby(strata_col).z.transform("mean")
    psu["m_h"] = psu.groupby(strata_col).z.transform("count")
    if (psu["m_h"] < 2).any():
        raise ValueError("Singleton PSU stratum requires an explicit NHANES variance rule")
    psu["ss"] = (psu.z - psu.stratum_mean) ** 2
    var_by_h = (psu.ss * psu.m_h / (psu.m_h - 1)).groupby(psu[strata_col]).sum()
    variance = float(var_by_h.sum())
    se = float(np.sqrt(max(variance, 0)))
    n_psu = int(len(psu))
    n_strata = int(psu[strata_col].nunique())
    dfree = n_psu - n_strata
    crit = float(t.ppf(0.975, dfree))
    return {"estimate": theta, "se_taylor": se, "df": dfree,
            "ci95_lower": max(0.0, theta - crit * se), "ci95_upper": min(1.0, theta + crit * se),
            "weighted_denominator": den, "n_psu": n_psu, "n_strata": n_strata,
            "variance_method": "Taylor linearization of weighted ratio; PSU totals centered within masked stratum; t(df=PSU-strata)"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(RAW))
    args = parser.parse_args()
    path = Path(args.input)
    d = pd.read_csv(path, low_memory=False)
    expected = {6: "2009-2010", 7: "2011-2012"}
    if d.SEQN.isna().any() or d.SEQN.duplicated().any():
        raise SystemExit("FAIL: SEQN missing/duplicated")
    if not d.SDDSRVYR.map(expected).eq(d.Cycle.astype(str)).all():
        raise SystemExit("FAIL: Cycle/SDDSRVYR mismatch")
    weight_err = (d.WTMEC4YR - d.WTMEC2YR / 2).abs()
    if weight_err.max() > 1e-6:
        raise SystemExit("FAIL: WTMEC4YR != WTMEC2YR/2")

    valid_pairs = []
    invalid_counts = np.zeros(len(d), dtype=int)
    unpaired_counts = np.zeros(len(d), dtype=int)
    paired_counts = np.zeros(len(d), dtype=int)
    ss, dd = [], []
    for i in range(1, 5):
        s, b = d[f"BPXSY{i}"], d[f"BPXDI{i}"]
        paired = s.notna() & b.notna()
        valid = paired & (s > b) & (s <= 300) & (b >= 0) & ((s % 2) == 0) & ((b % 2) == 0)
        invalid_counts += (paired & ~valid).to_numpy(int)
        unpaired_counts += (s.notna() ^ b.notna()).to_numpy(int)
        paired_counts += paired.to_numpy(int)
        valid_pairs.append(valid)
        ss.append(s.where(valid)); dd.append(b.where(valid))
    S, D = pd.concat(ss, axis=1), pd.concat(dd, axis=1)
    nread = S.notna().sum(axis=1)
    mean_s, mean_d = S.mean(axis=1), D.mean(axis=1)

    base = (d.RIDAGEYR >= 18) & (d.RIDSTATR == 2) & (d.WTMEC4YR > 0)
    metrics = {}
    for min_readings, name in [(1, "at_least_1_valid_reading"), (2, "primary_at_least_2_valid_readings"), (3, "sensitivity_3_valid_readings")]:
        domain = base & (nread >= min_readings)
        y = ((mean_s >= 130) | (mean_d >= 80)).astype(int)
        weighted = survey_ratio_taylor(d, domain, y)
        metrics[name] = {"n": int(domain.sum()), "events": int((domain & (y == 1)).sum()),
                         "unweighted_prevalence": float(y[domain].mean()), **weighted}
    sens_140 = ((mean_s >= 140) | (mean_d >= 90)).astype(int)
    dom2 = base & (nread >= 2)
    metrics["sensitivity_threshold_140_90"] = {
        "n": int(dom2.sum()), "events": int((dom2 & (sens_140 == 1)).sum()),
        "unweighted_prevalence": float(sens_140[dom2].mean()),
        **survey_ratio_taylor(d, dom2, sens_140),
    }

    strict = d.loc[dom2].copy()
    missingness = {c: {"n_missing": int(strict[c].isna().sum()), "pct_missing": float(strict[c].isna().mean())}
                   for c in ["RIDAGEYR", "BMXBMI", "BMXWAIST", "BPXPLS", "INDFMPIR", "RIAGENDR", "RIDRETH1"]}
    psu = d.loc[d.WTMEC4YR > 0].groupby("SDMVSTRA").SDMVPSU.nunique()
    report = {
        "source_file": path.name, "sha256": sha256(path), "shape": list(d.shape),
        "rows_by_cycle": {str(k): int(v) for k, v in d.Cycle.value_counts().sort_index().items()},
        "sddsrvyr_by_cycle": {str(k): int(v) for k, v in d.SDDSRVYR.value_counts().sort_index().items()},
        "seqn": {"missing": int(d.SEQN.isna().sum()), "unique": int(d.SEQN.nunique()), "duplicates": int(d.SEQN.duplicated().sum())},
        "weight_validation": {"max_abs_wtmec4yr_minus_half_wtmec2yr": float(weight_err.max()),
                               "zero_wtmec4yr_rows": int((d.WTMEC4YR == 0).sum())},
        "design": {"strata": int(d.loc[d.WTMEC4YR > 0, "SDMVSTRA"].nunique()),
                   "psu": int(d.loc[d.WTMEC4YR > 0, ["SDMVSTRA", "SDMVPSU"]].drop_duplicates().shape[0]),
                   "psus_per_stratum_distribution": {str(k): int(v) for k, v in psu.value_counts().sort_index().items()},
                   "strata_psu_df": int(d.loc[d.WTMEC4YR > 0, ["SDMVSTRA", "SDMVPSU"]].drop_duplicates().shape[0] - psu.size)},
        "bp_pair_validation": {"paired_measurements": int(paired_counts.sum()),
                               "invalid_paired_readings": int(invalid_counts.sum()),
                               "unpaired_single_values": int(unpaired_counts.sum()),
                               "valid_readings_per_person_in_adult_mec_domain": {str(k): int(v) for k, v in nread.loc[base].value_counts().sort_index().items()},
                               "dbp_zero_readings_in_adult_mec_domain": int(sum(((d[f"BPXDI{i}"] == 0) & d[f"BPXSY{i}"].notna() & base).sum() for i in range(1, 5))),
                               "participants_with_any_dbp_zero": int((((d[[f"BPXDI{i}" for i in range(1,5)]] == 0).any(axis=1)) & base).sum()),
                               "dbp_zero_valid_per_cdc_codebook": True},
        "endpoint": {"name": "survey_measured_elevated_bp_single_exam", "definition": "Mean of valid paired readings: mean SBP >=130 OR mean DBP >=80; not confirmed clinical hypertension.",
                     "primary_minimum_valid_readings": 2, "results": metrics},
        "predictor_missingness_primary_sample": missingness,
        "questionnaire_fields_available": {c: c in d.columns for c in ["BPQ020", "BPQ030", "BPQ040A", "BPQ050A"]},
        "interpretation": [
            "User-supplied merged extract corroborates official cycle, variable and weight structure; full lineage from individual CDC XPT files still requires original component files and checksums.",
            "Primary outcome is single-visit measured elevated BP, not a clinical diagnosis or longitudinal incident hypertension.",
            "DBP=0 is retained because CDC BPX codebook permits zero diastolic values; invalid pair checks are applied at reading level.",
            "WTMEC4YR is used for combined 2009-2012 MEC exam analyses; use survey design strata/PSU for population variance.",
            "BPQ diagnosis/treatment variables are absent; merge cycle-specific BPQ_F/BPQ_G by SEQN if a self-reported diagnosis endpoint is required.",
            "Model performance on a random holdout is internal validation, not population inference and not independent external validation."
        ]
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "NHANES_CDC_SOURCE_AUDIT_V1.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{"endpoint": k, **v} for k, v in metrics.items()]).to_csv(OUT / "NHANES_CDC_ENDPOINT_SENSITIVITY.csv", index=False)
    strict.to_csv(ROOT / "data/processed/hypertension_nhanes_cdc_strict_v3.csv", index=False)
    print(json.dumps({"sha256": report["sha256"], "rows": report["shape"], "primary": metrics["primary_at_least_2_valid_readings"],
                      "bpq_fields": report["questionnaire_fields_available"], "design": report["design"]}, indent=2))

if __name__ == "__main__":
    main()
