#!/usr/bin/env python3
"""Full research benchmark (V6): 5 models x 5 outer x 3 inner x 5 repeats, strict_v3, resumable.

Chạy tuần tự từ task rẻ đến đắt; mỗi repeat được checkpoint nguyên tử nên có thể dừng/chạy lại.
Không giới hạn thời gian mỗi task (khác run_revision_v5_matrix.py dùng timeout=120s).
"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "revision_v6_execution"; (OUT / "logs").mkdir(parents=True, exist_ok=True)
TASKS = [("hypertension_nhanes_cdc", "full"), ("cardio", "screening"), ("cardio", "full"),
         ("diabetes", "screening"), ("diabetes", "full"), ("hypertension", "full")]
only = sys.argv[1:]  # tùy chọn: disease:track
env = os.environ.copy()
env.update({"PYTHONPATH": str(ROOT / "src"), "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8", **{k: "1" for k in
            ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}})
for disease, track in TASKS:
    if only and f"{disease}:{track}" not in only:
        continue
    tag = disease if track == "full" else f"{disease}_screening"
    cmd = [sys.executable, "src/repeated_nested_cv.py", "--disease", disease, "--mode", "research", "--track", track,
           "--cleaning-policy", "strict_v3", "--ignore-overrides"]
    t = time.time(); started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(OUT / "logs" / f"{tag}_strict_v3_full.log", "a", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    rec = {"disease": disease, "track": track, "cleaning_policy": "strict_v3", "mode": "research", "full_spec": True,
           "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "seconds": round(time.time() - t, 1), "returncode": p.returncode,
           "status": "COMPLETE" if p.returncode == 0 else "FAILED"}
    with open(OUT / "run_full_benchmark_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)
