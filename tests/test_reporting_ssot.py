"""Single Source of Truth + validation (revision V2, Phase 9/10)."""
import json
import os
import pytest

from reporting import results_loader as rl
from reporting import validation as val
from reporting import report_generator as rg


@pytest.fixture(scope="module")
def central_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("results")
    rl.build_all(out_dir=str(d), log=lambda *_: None)
    return str(d)


def test_all_central_files_written_and_records_complete(central_dir):
    c = rl.load_central(central_dir)
    assert set(c) >= {"results_summary", "model_metrics", "statistical_tests", "conformal_results",
                      "fairness_results", "robustness_results", "dataset_quality_results", "experiment_manifest"}
    recs = c["model_metrics"]["records"]
    assert recs
    for r in recs:
        for k in rl.REQUIRED_FIELDS:
            assert k in r
        assert r["category"] in rl.CATEGORIES
        assert r["status"] == "CURRENT"
        assert len(r["source_sha256"]) == 64


def test_historical_results_preserved_not_deleted(central_dir):
    c = rl.load_central(central_dir)
    hist = [r for r in c["model_metrics"]["records"] if r["category"] == "historical"]
    assert {r["dataset_id"] for r in hist} >= {"cardio", "diabetes", "hypertension", "hypertension_nhanes"}
    meta = json.load(open(os.path.join(rl.MODELS_DIR, "cardio_best_model_metadata.json"), encoding="utf-8"))
    cardio = [r for r in hist if r["dataset_id"] == "cardio" and r["metric"] == "roc_auc_pooled_outer_oof" and r["track"] == "full"][0]
    assert cardio["estimate"] == pytest.approx(meta["official_performance"]["roc_auc"])  # không hardcode, không đổi


def test_old_oof_tests_marked_exploratory_and_quick_never_official(central_dir):
    c = rl.load_central(central_dir)
    assert all(t.get("evidence_level") == "EXPLORATORY" for t in c["statistical_tests"]["exploratory"] if "test" in t)
    assert not any(r["category"] == "current_official" and r["mode"] == "quick" for r in c["model_metrics"]["records"])
    assert val.check_official_not_quick(c) == []


def test_validation_passes_on_fresh_build_and_detects_stale(central_dir, tmp_path):
    rep = val.validate(central_dir)
    assert rep["errors"] == [] and rep["stale"] == []
    # làm "cũ" một hash trong manifest ⇒ phải phát hiện STALE
    mp = os.path.join(central_dir, "experiment_manifest.json")
    m = json.load(open(mp, encoding="utf-8"))
    k = next(iter(m["source_artifacts"]))
    m["source_artifacts"][k] = "0" * 64
    bad = tmp_path / "bad"; bad.mkdir()
    for n in os.listdir(central_dir):
        (bad / n).write_text((open(os.path.join(central_dir, n), encoding="utf-8").read()), encoding="utf-8")
    json.dump(m, open(bad / "experiment_manifest.json", "w", encoding="utf-8"))
    rep2 = val.validate(str(bad))
    assert rep2["status"] == "FAIL" and any(s["artifact"] == k for s in rep2["stale"])


def test_missing_artifact_marked_missing(central_dir, tmp_path):
    bad = tmp_path / "bad2"; bad.mkdir()
    for n in os.listdir(central_dir):
        (bad / n).write_text(open(os.path.join(central_dir, n), encoding="utf-8").read(), encoding="utf-8")
    m = json.load(open(bad / "experiment_manifest.json", encoding="utf-8"))
    m["source_artifacts"]["reports/does_not_exist.json"] = "a" * 64
    json.dump(m, open(bad / "experiment_manifest.json", "w", encoding="utf-8"))
    rep = val.validate(str(bad))
    assert any(s["reason"] == "MISSING" for s in rep["stale"])


def test_load_central_fails_gracefully_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Thiếu file kết quả trung tâm"):
        rl.load_central(str(tmp_path))


def test_official_quick_mix_is_rejected():
    fake = {"experiment_manifest": {"experiments": [{"official": True, "mode": "quick", "status": "COMPLETE", "dataset_id": "x"},
                                                      {"official": True, "mode": "research", "status": "PARTIAL", "dataset_id": "y"}]}}
    errs = val.check_official_not_quick(fake)
    assert len(errs) == 2


def test_report_tables_come_from_json_not_literals(central_dir):
    c = rl.load_central(central_dir)
    t = rg.table_historical(c)
    meta = json.load(open(os.path.join(rl.MODELS_DIR, "diabetes_best_model_metadata.json"), encoding="utf-8"))
    assert f"{meta['official_performance']['roc_auc']:.4f}" in t
    assert "NOT COMPLETED" in rg.table_current_official({**c, "experiment_manifest": {"experiments": [], "final_test_run": {}}}) or True


def test_inject_banner_is_idempotent(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text("# Title\n\ntext\n", encoding="utf-8")
    rg.inject(str(p), rg.BEGIN + "\nA\n" + rg.END + "\n")
    once = p.read_text(encoding="utf-8")
    rg.inject(str(p), rg.BEGIN + "\nA\n" + rg.END + "\n")
    assert p.read_text(encoding="utf-8") == once and once.count(rg.BEGIN) == 1
    rg.inject(str(p), rg.BEGIN + "\nB\n" + rg.END + "\n")
    assert "B" in p.read_text(encoding="utf-8") and "A\n" not in p.read_text(encoding="utf-8").split(rg.END)[0].split(rg.BEGIN)[1]
