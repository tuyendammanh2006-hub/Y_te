#!/usr/bin/env python3
"""Run strict_v3 exact-profile grouped Nested CV as sensitivity analysis for all tasks.
Uses QUICK profile and 2 repeats; not an official final estimate.
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"reports/revision_v5_execution"; OUT.mkdir(parents=True,exist_ok=True)
TASKS=[("cardio","full"),("cardio","screening"),("diabetes","full"),("diabetes","screening"),("hypertension","full"),("hypertension_nhanes_cdc","full")]
LOG=OUT/"grouped_matrix_log.jsonl"; results=[]
env=os.environ.copy(); env.update({"PYTHONPATH":str(ROOT/"src"),"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1"})
for disease,track in TASKS:
    tag=disease if track=="full" else disease+"_screening"
    cmd=[sys.executable,"src/repeated_nested_cv.py","--disease",disease,"--mode","quick","--track",track,
         "--repeats","2","--cleaning-policy","strict_v3","--grouping-strategy","exact_feature_vector","--no-resume"]
    rec={"disease":disease,"track":track,"policy":"strict_v3","grouping":"exact_feature_vector","started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    t=time.time()
    try:
        p=subprocess.run(cmd,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=240)
        rec.update({"status":"COMPLETE" if p.returncode==0 else "FAILED","returncode":p.returncode,"stdout_tail":p.stdout[-4000:]})
    except subprocess.TimeoutExpired as e:
        rec.update({"status":"TIMEOUT","stdout_tail":str(e.stdout)[-3000:]})
    rec["seconds"]=round(time.time()-t,2); rec["finished_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    with LOG.open("a",encoding="utf-8") as f: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    results.append(rec); print(json.dumps({k:rec[k] for k in ["disease","track","status","seconds"]}),flush=True)
    logdir=OUT/"logs"; logdir.mkdir(exist_ok=True); (logdir/f"{tag}_strict_group_exact.log").write_text(rec.get("stdout_tail",""),encoding="utf-8")
print(json.dumps({"complete":sum(x["status"]=="COMPLETE" for x in results),"total":len(results),"results":results},ensure_ascii=False,indent=2))
