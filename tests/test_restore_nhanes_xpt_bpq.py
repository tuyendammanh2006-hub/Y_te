"""Kiểm tra logic restore_nhanes_xpt_bpq.py bằng XPT TỔNG HỢP (không phải dữ liệu CDC)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pyreadstat = pytest.importorskip("pyreadstat")
import restore_nhanes_xpt_bpq as r


def _csv():
    return pd.DataFrame({"SEQN": [1, 2, 3, 4], "Cycle": ["2009-2010"] * 4, "RIAGENDR": [1, 2, 1, 2], "BMXBMI": [20.5, 30.1, np.nan, 25.0]})


def test_reconcile_detects_match_and_mismatch(tmp_path):
    p = tmp_path / "X.xpt"
    pyreadstat.write_xport(pd.DataFrame({"SEQN": [1, 2, 3, 4], "RIAGENDR": [1, 2, 1, 2], "BMXBMI": [20.5, 30.1, np.nan, 25.0]}), str(p), table_name="DEMO", file_format_version=5)
    ok = r.reconcile(_csv(), r.read_xpt(p), "DEMO", "2009-2010")
    assert ok["fully_consistent"] and ok["columns_compared"] == 2
    pyreadstat.write_xport(pd.DataFrame({"SEQN": [1, 2, 3], "RIAGENDR": [1, 1, 1], "BMXBMI": [20.5, 30.1, np.nan]}), str(p), table_name="DEMO", file_format_version=5)
    bad = r.reconcile(_csv(), r.read_xpt(p), "DEMO", "2009-2010")
    assert not bad["fully_consistent"] and bad["csv_seqn_not_in_xpt"] == 1 and bad["mismatched_columns"] == {"RIAGENDR": 1}


def test_endpoint_sensitivity_on_synthetic_cohort():
    rng = np.random.default_rng(0); n = 400
    cohort = pd.DataFrame({"SEQN": np.arange(n), "_label": rng.integers(0, 2, n), "WTMEC4YR": rng.uniform(1, 3, n),
                           "SDMVSTRA": np.repeat(np.arange(10), 40), "SDMVPSU": np.tile([1, 2], 200)})
    bpq = pd.DataFrame({"SEQN": np.arange(n), "BPQ020": rng.choice([1, 2], n), "BPQ050A": rng.choice([1, 2], n)})
    out = r.endpoint_sensitivity(cohort, bpq)
    assert out.iloc[0]["n_domain"] == n and 0 <= out.iloc[0]["prevalence_weighted_WTMEC4YR"] <= 1
    assert {"D_measured_elevated_OR_on_medication"} <= set(out.variant.str.split(" ").str[0])
