"""Test mô phỏng độ bao phủ CI hiệu chỉnh Nadeau–Bengio (revision V3)."""
import stat_validation_sim as svs


def test_nb_ci_coverage_simulation_runs_and_beats_naive():
    res = svs.simulate_nb_coverage(n=400, k=5, repeats=5, n_sim=60, alpha=0.05, seed=123)
    assert 0.5 < res["true_expected_auc"] < 1.0
    assert res["nadeau_bengio_ci"]["mean_width"] > res["naive_ci"]["mean_width"]
    assert res["nadeau_bengio_ci"]["empirical_coverage"] >= res["naive_ci"]["empirical_coverage"]
    assert 0.80 <= res["nadeau_bengio_ci"]["empirical_coverage"] <= 1.0
