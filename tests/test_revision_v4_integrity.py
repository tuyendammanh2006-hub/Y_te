"""Regression tests for versioned data-cleaning policies (revision V4)."""
import pytest

from data_pipeline import clean, load_raw


@pytest.mark.parametrize("disease", ["cardio", "diabetes", "hypertension", "hypertension_nhanes"])
def test_cleaning_policy_rejects_unknown_name(disease):
    raw = load_raw(disease)
    with pytest.raises(ValueError, match="policy"):
        clean(disease, raw, policy="unknown_policy")


def test_diabetes_strict_policy_does_not_clip_source_age_or_create_duplicates():
    raw = load_raw("diabetes")
    legacy = clean("diabetes", raw, policy="legacy_v2")
    strict = clean("diabetes", raw, policy="strict_v3")

    assert len(legacy) == 96_128
    assert legacy.duplicated().sum() == 11
    assert len(strict) == 96_128
    assert strict.duplicated().sum() == 0
    assert (strict["age"] < 1).sum() == 910
    assert strict["age"].min() < 1


def test_nhanes_strict_policy_removes_nonpositive_blood_pressure_before_labeling():
    raw = load_raw("hypertension_nhanes")
    legacy = clean("hypertension_nhanes", raw, policy="legacy_v2")
    strict = clean("hypertension_nhanes", raw, policy="strict_v3")

    assert len(legacy) == 4_177
    assert (legacy["BPDiaAve"] <= 0).sum() == 19
    assert len(strict) == 4_158
    assert (strict["BPSysAve"] <= 0).sum() == 0
    assert (strict["BPDiaAve"] <= 0).sum() == 0


def test_cardio_and_hypertension_cleaning_counts_are_unchanged_between_policies():
    for disease, expected in [("cardio", 68_699), ("hypertension", 174_982)]:
        raw = load_raw(disease)
        legacy = clean(disease, raw, policy="legacy_v2")
        strict = clean(disease, raw, policy="strict_v3")
        assert len(legacy) == expected
        assert len(strict) == expected
        assert legacy["_label"].mean() == pytest.approx(strict["_label"].mean())
