import numpy as np
import pandas as pd
import pytest
from config import DISEASE_CONFIGS
from data_pipeline import load_raw, clean, get_feature_frame, get_screening_features


def test_cdc_source_has_unique_participant_ids_and_expected_cycles():
    raw = load_raw("hypertension_nhanes_cdc")
    assert raw.shape == (20293, 112)
    assert raw.SEQN.is_unique
    assert raw.SDDSRVYR.value_counts().to_dict() == {6: 10537, 7: 9756}
    assert (raw.WTMEC4YR.sub(raw.WTMEC2YR / 2).abs().max() < 1e-6)


def test_cdc_cleaning_uses_weighted_adult_mec_domain_and_valid_bp_pairs():
    d = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), "strict_v3")
    assert len(d) == 11335
    assert d.SEQN.is_unique
    assert (d.RIDAGEYR >= 18).all() and (d.RIDSTATR == 2).all() and (d.WTMEC4YR > 0).all()
    assert (d.BPXSY_n_valid >= 2).all()
    assert (d.BPXSY_mean > d.BPXDI_mean).all()
    assert set(d._label.unique()) == {0, 1}


def test_zero_diastolic_reading_is_not_dropped_as_invalid():
    d = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), "strict_v3")
    assert (d[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]] == 0).any(axis=None)
    assert (d.BPXSY_invalid_pair_count == 0).all()


def test_legacy_vs_strict_minimum_reading_sensitivity_is_explicit():
    raw = load_raw("hypertension_nhanes_cdc")
    legacy = clean("hypertension_nhanes_cdc", raw, "legacy_v2")
    strict = clean("hypertension_nhanes_cdc", raw, "strict_v3")
    assert len(legacy) == 11428
    assert len(strict) == 11335
    assert len(legacy) - len(strict) == 93


def test_cdc_screening_features_exclude_same_exam_pulse_and_waist():
    d = clean("hypertension_nhanes_cdc", load_raw("hypertension_nhanes_cdc"), "strict_v3")
    numeric, categorical = get_screening_features("hypertension_nhanes_cdc")
    X = get_feature_frame("hypertension_nhanes_cdc", d, numeric, categorical)
    assert "BPXPLS" not in X and "BMXWAIST" not in X
    assert "BPXSY_mean" not in X and "BPXDI_mean" not in X
    assert "SEQN" not in X and "WTMEC4YR" not in X


def test_old_package_nhanes_source_is_explicitly_deprecated():
    cfg = DISEASE_CONFIGS["hypertension_nhanes"]
    assert cfg["screening_status"] == "deprecated_source_not_for_primary_inference"
