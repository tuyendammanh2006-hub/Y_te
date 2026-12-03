"""Tạo baseline_artifact_inventory.json: SHA256 + kích thước + mtime của mọi artifact
trước khi bắt đầu revision V2 (Phase 0). Chạy: python src/revision_tools/make_inventory.py <out.json>"""
import hashlib, json, os, sys, time, platform

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "revision_v2"}
GROUPS = ["data/raw", "data/processed", "models", "reports", "src", "app", "tests",
          "images", "slides", "submission", "notebooks", "assets"]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(out_path):
    inv = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "python": platform.python_version(), "purpose": "baseline snapshot before revision V2",
           "groups": {}}
    for g in GROUPS:
        base = os.path.join(ROOT, g)
        files = []
        if os.path.isdir(base):
            for dp, dn, fn in os.walk(base):
                dn[:] = [d for d in dn if d not in SKIP_DIRS]
                for name in sorted(fn):
                    p = os.path.join(dp, name)
                    files.append({"path": os.path.relpath(p, ROOT).replace(os.sep, "/"),
                                  "bytes": os.path.getsize(p), "sha256": sha256(p)})
        inv["groups"][g] = {"n_files": len(files), "total_bytes": sum(f["bytes"] for f in files), "files": files}
    for top in ["README.md", "requirements.txt", "run_app.py"]:
        p = os.path.join(ROOT, top)
        if os.path.exists(p):
            inv.setdefault("top_level", []).append({"path": top, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(inv, f, ensure_ascii=False, indent=1)
    print({g: v["n_files"] for g, v in inv["groups"].items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reports", "revision_v2", "baseline_artifact_inventory.json"))
