# NHANES CDC 2009-2012 — source audit and replacement decision

**File supplied by the author:** `data/raw/nhanes_cdc_2009_2012.csv`  
**SHA-256:** `57ba3b9c02e70de72329d4099087d8957110c5151cfaebe7b4eed0df8a7373a3`  
**Shape:** 20,293 rows × 112 columns.  
**Cycles:** SDDSRVYR=6 (2009-2010), 10,537 rows; SDDSRVYR=7 (2011-2012), 9,756 rows.

## Source verification status

The supplied extract is structurally consistent with official CDC/NCHS NHANES 2009-2010 and 2011-2012 documentation: cycle codes, SEQN, examination status, demographic/exam variables, BPX readings, masked strata/PSU and two-year MEC weights are present. SEQN is unique (20,293/20,293). The combined MEC weight satisfies `WTMEC4YR = WTMEC2YR / 2` for every row, matching CDC's guidance for combining these two adjacent cycles.

**Provenance status (updated 30 Nov / 03 Dec 2026):** **XPT-RECONCILED.** Initially only the merged CSV was supplied; subsequently all 8 official CDC XPT component files (`DEMO_F/G`, `BMX_F/G`, `BPX_F/G`, `BPQ_F/G`) were stored in `data/raw/nhanes_xpt/`, SHA-256 hashed in `data/raw/XPT_MANIFEST.json`, and reconciled by `SEQN` via `scripts/restore_nhanes_xpt_bpq.py` (`reports/revision_v6_execution/XPT_RECONCILIATION.json`: `fully_consistent = true`, `0` mismatched columns). `BPQ020/030/040A/050A` are merged into `data/raw/nhanes_cdc_2009_2012_bpq.csv` with weighted endpoint sensitivity in `reports/revision_v6_execution/NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`. Note: `XPT_MANIFEST.json` records `bytes` and `sha256`; HTTP download headers are absent because XPT files were already present on disk when `--xpt-dir` / `--download` ran.

Official documentation:
- CDC NHANES weighting tutorial: https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx — for 2009-2012, construct 4-year MEC weights as 0.5 × WTMEC2YR.
- DEMO_F (2009-2010): https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/DEMO_F.htm
- DEMO_G (2011-2012): https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.htm
- BPX_F / BPX_G documentation: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPX_F.htm and https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.htm
- BPQ_F / BPQ_G documentation: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPQ_F.htm and https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPQ_G.htm

## Data quality and sample flow

| Gate | N |
|---|---:|
| Supplied merged extract | 20,293 |
| Adults (RIDAGEYR ≥ 18) | 12,391 |
| Adult + MEC examined (RIDSTATR=2) + positive WTMEC4YR | 11,975 |
| At least one valid paired BP reading | 11,428 |
| Primary analysis: at least two valid paired BP readings | 11,335 |

There are 29 masked strata and 62 masked PSUs among positive-weight MEC records. The PSU count distribution per stratum is 25 strata with 2 PSUs and 4 strata with 3 PSUs (33 design degrees of freedom = 62 - 29). SDMVPSU values 1-3 are documented by CDC and must not be treated as an error.

## Blood-pressure measurement validation

The paired readings BPXSY1-4 and BPXDI1-4 were checked individually. The rule retains a paired reading only when both values are present, SBP > DBP, SBP ≤ 300 mmHg and both values are even, consistent with CDC's BPX data processing specifications. **DBP=0 is valid under the CDC codebook and is retained**; it is not silently converted to missing or filtered out. This extract had zero paired readings violating the above rules. There were 239 DBP=0 readings among the adult positive-weight MEC domain.

The primary endpoint is an operational, single-exam survey-measured elevated BP label:

`mean(valid paired SBP readings) ≥ 130 OR mean(valid paired DBP readings) ≥ 80`.

This is **not a confirmed clinical hypertension diagnosis**, because it is derived from measurements taken at one survey examination, not repeated measurements across separate visits or a clinician-adjudicated diagnosis. Primary inclusion requires at least two valid paired readings; the ≥1-reading analysis is a prespecified sensitivity analysis.

## Primary endpoint descriptive estimates

For the ≥2-reading primary sample, N=11,335, events=4,204:
- Unweighted sample proportion: 37.09%.
- WTMEC4YR weighted proportion: 34.11%.
- Taylor-linearized 95% CI using SDMVSTRA/SDMVPSU and t(df=33): 32.33%-35.89%.

Sensitivity checks:
- ≥1 valid reading: N=11,428; unweighted 37.16%; weighted 34.20% (95% design-based CI 32.42%-35.98%).
- ≥3 valid readings: N=11,219; unweighted 36.95%; weighted 34.00% (95% design-based CI 32.20%-35.79%).
- Alternative 140/90 threshold (≥2 readings): N=11,335; events=1,965; unweighted 17.34%; weighted 14.30% (95% design-based CI must be retrieved from `NHANES_CDC_SOURCE_AUDIT_V1.json`).

These estimates describe this four-year NHANES sample using the combined MEC exam weights; they are not model performance metrics and do not establish a diagnosis.

## Predictor availability and endpoint separation

Primary available predictors for the CDC model are age (RIDAGEYR), BMI (BMXBMI), waist circumference (BMXWAIST), pulse (BPXPLS), family income-to-poverty ratio (INDFMPIR), gender (RIAGENDR) and harmonized race/ethnicity (RIDRETH1). `SEQN`, weights, strata, PSU, cycle and the BP readings used to construct the target are never model predictors.

`BPQ020`, `BPQ030`, `BPQ040A` and `BPQ050A` are absent from the supplied extract. These are questionnaire items about clinician-told hypertension, repeated clinician confirmation and medication advice/use. To create a self-reported diagnosed/treatment endpoint, merge official BPQ_F and BPQ_G files by SEQN and harmonize coding across cycles. When BPQ questionnaire data are merged to MEC examination records, CDC instructs analysts to use exam sample weights.

## Replacement decision

- The old R-package `NHANES` teaching resample remains archived as `data/raw/archive/nhanes_r_package_resample_legacy.csv` and its previous metrics are historical only.
- `hypertension_nhanes_cdc` is the new primary NHANES-derived analysis key.
- Do not reuse old NHANES model weights, calibration, conformal or fairness artifacts with the new endpoint/schema.
- The new CDC-derived endpoint is for internal model development/validation within NHANES only. It is not an independent external cohort and is not clinical deployment validation.
