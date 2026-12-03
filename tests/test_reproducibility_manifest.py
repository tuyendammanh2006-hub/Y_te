"""Verify that the checked-in raw-data fingerprints remain reproducible."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "reports" / "reproducibility_manifest.json"


def test_raw_dataset_fingerprints_match_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for filename, expected in manifest["raw_datasets"].items():
        path = ROOT / "data" / "raw" / filename
        assert path.exists(), f"Missing raw dataset: {filename}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected["sha256"], (
            f"Raw dataset changed without updating manifest: {filename}"
        )
        assert path.stat().st_size == expected["bytes"], (
            f"Raw dataset size changed without updating manifest: {filename}"
        )
