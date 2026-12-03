#!/usr/bin/env python3
"""Run the six predeclared datasets/tracks under legacy_v2 and strict_v3 in one locked env.

Uses the predeclared QUICK profile (3 outer x 2 inner, 2 models, 2 repeats):
DEVELOPMENT / SENSITIVITY DIAGNOSTIC ONLY, not the final official research profile.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PY=sys.executable
TASKS=[
    ("cardio","full"),
    ("cardio","screening"),
    ("diabetes","full"),
    ("diabetes","screening"),
    ("hypertension","full"),
    ("hypertension_nhanes_cdc","full"),
]
POLICIES=["legacy_v2","strict_v3"]
OUT=ROOT/"reports/revision_v5_execution"
OUT.mkdir(parents=True,exist_ok=True)
LOG=OUT/"run_matrix_log.jsonl"
RUNS=[]
completed=set()
if LOG.exists():
    for line in LOG.read_text(encoding="utf-8").splitlines():
        try:
            old=json.loads(line)
            if old.get("status")=="COMPLETE": completed.add((old.get("disease"),old.get("track"),old.get("cleaning_policy")))
        except Exception: pass
for policy in POLICIES:
    for disease,track in TASKS:
        if (disease,track,policy) in completed:
            print(json.dumps({"disease":disease,"track":track,"cleaning_policy":policy,"status":"SKIP_ALREADY_COMPLETE"}),flush=True)
            continue
        tag=disease if track=="full" else f"{disease}_screening"
        rec={"disease":disease,"track":track,"cleaning_policy":policy,"mode":"quick","repeats":2,
             "started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        cmd=[PY,"src/repeated_nested_cv.py","--disease",disease,"--mode","quick","--track",track,
             "--repeats","2","--cleaning-policy",policy,"--no-resume"]
        env=os.environ.copy(); env.update({"PYTHONPATH":str(ROOT/"src"),"OMP_NUM_THREADS":"1",
             "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
             "VECLIB_MAXIMUM_THREADS":"1"})
        t=time.time()
        try:
            p=subprocess.run(cmd,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            rec.update({"returncode":p.returncode,"seconds":round(time.time()-t,2),"stdout_tail":p.stdout[-5000:],
                        "status":"COMPLETE" if p.returncode==0 else "FAILED"})
        except subprocess.TimeoutExpired as e:
            rec.update({"seconds":round(time.time()-t,2),"status":"TIMEOUT",
                        "stdout_tail":(e.stdout or b"").decode(errors="replace")[-3000:] if isinstance(e.stdout,bytes) else str(e.stdout)[-3000:]})
        rec["finished_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
        with LOG.open("a",encoding="utf-8") as f: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
        RUNS.append(rec)
        print(json.dumps({k:rec[k] for k in ["disease","track","cleaning_policy","status","seconds"]},ensure_ascii=False),flush=True)
        # Keep the exact stdout log as an artifact for failures/warnings too.
        logdir=OUT/"logs"; logdir.mkdir(exist_ok=True)
        (logdir/f"{tag}_{policy}.log").write_text(rec.get("stdout_tail", ""),encoding="utf-8")
print(json.dumps({"completed":sum(r["status"]=="COMPLETE" for r in RUNS),"total":len(RUNS),"runs":RUNS},ensure_ascii=False,indent=2))
