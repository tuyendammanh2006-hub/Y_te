"""Data integrity (revision V2, Phase 10): SHA256, shape, target consistency, duplicates, missingness, dtype."""
import json
import os
import hashlib
import numpy as np
import pandas as pd
import pytest

from config import RAW_DIR, DISEASE_CONFIGS
from data_pipeline import load_raw, clean

REG = os.path.join(RAW_DIR, "provenance_registry.json")


@pytest.fixture(scope="module")
def registry():
    return json.load(open(REG, encoding="utf-8"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def test_registry_hashes_match_files(registry):
    root = os.path.dirname(os.path.dirname(RAW_DIR.rstrip("/\\")))
    for name, d in registry["datasets"].items():
        for key in ("original_file", "analysis_file"):
            f = d.get(key)
            if f:
                p = os.path.join(root, f["file"])
                assert os.path.exists(p), p
                assert _sha(p) == f["sha256"], f"hash đổi: {f['file']}"


def test_registry_row_counts_match_cleaned_pipeline(registry):
    for name, d in registry["datasets"].items():
        df = clean(name, load_raw(name))
        assert len(df) == d["n_after_pipeline_clean"], name
        assert df["_label"].isin([0, 1]).all()
        assert abs(df["_label"].mean() - d["positive_rate_after_clean"]) < 1e-9


def test_unverified_metadata_never_filled_in_for_kaggle(registry):
    for name in ("cardio", "diabetes", "hypertension"):
        d = registry["datasets"][name]
        for k in ("original_url", "uploader_or_organization", "license", "version_or_snapshot", "access_date"):
            assert d[k] == "UNVERIFIED SOURCE METADATA", f"{name}.{k} không được điền khi chưa xác minh"
    assert registry["datasets"]["cardio"]["candidate_source_unverified"]["verified"] is False


def test_cardio_lineage_findings_are_reproducible(registry):
    raw = pd.read_csv(os.path.join(RAW_DIR, "cardio_train.csv"), sep=";")
    cl = pd.read_csv(os.path.join(RAW_DIR, "cardio_train_cleaned.csv"))
    assert len(raw) - len(cl) == 1277
    assert set(cl["id"]) <= set(raw["id"])
    m = raw.merge(cl, on="id", suffixes=("_r", "_c"))
    swapped = int(((m.ap_hi_r == m.ap_lo_c) & (m.ap_lo_r == m.ap_hi_c) & (m.ap_hi_r != m.ap_hi_c)).sum())
    assert swapped == 101
    assert "101" in registry["datasets"]["cardio"]["exclusion_criteria_original_to_cleaned"]


def test_nhanes_label_equals_acc_aha_rule_on_defining_features():
    df = clean("hypertension_nhanes", load_raw("hypertension_nhanes"))
    rule = ((df["BPSysAve"] >= 130) | (df["BPDiaAve"] >= 80)).astype(int)
    assert (rule.values == df["_label"].values).all()


def test_no_missing_in_required_model_inputs_after_clean_nhanes_and_label():
    df = clean("hypertension_nhanes", load_raw("hypertension_nhanes"))
    assert df["_label"].notna().all()
    cfg = DISEASE_CONFIGS["hypertension_nhanes"]
    assert df[cfg["defining_features"]].notna().all().all()


@pytest.mark.parametrize("disease", ["cardio", "diabetes", "hypertension", "hypertension_nhanes"])
def test_numeric_features_are_numeric_dtype(disease):
    df = clean(disease, load_raw(disease))
    for c in DISEASE_CONFIGS[disease]["numeric_features"]:
        assert pd.api.types.is_numeric_dtype(df[c]), f"{disease}.{c} không phải số"


def test_hypertension_kaggle_shape_and_no_duplicates():
    df = clean("hypertension", load_raw("hypertension"))
    assert len(df) == 174982
    assert df.duplicated().sum() == 0
