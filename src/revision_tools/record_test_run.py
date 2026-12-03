"""Ghi kết quả pytest thật (từ file log) vào reports/revision_v2/final_test_results.json. Không nhập tay số liệu.
Dùng: python src/revision_tools/record_test_run.py <pytest_log> <compile_rc>"""
import sys, re, json, time, platform, os
log = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"=+ ?(.*?) in ([\d.]+)s", log) or re.search(r"(\d+ (?:passed|failed).*?) in ([\d.]+)s", log)
line = [l for l in log.splitlines() if re.search(r"\d+ passed", l) or re.search(r"\d+ failed", l)][-1]
cnt = lambda k: int((re.search(rf"(\d+) {k}", line) or [0, 0])[1])
sec = float(re.search(r" in ([\d.]+)s", line).group(1))
import sklearn, pandas, numpy
out = {"status": "RUN", "passed": cnt("passed"), "failed": cnt("failed"), "skipped": cnt("skipped"), "warnings": cnt("warnings"),
       "seconds": sec, "summary_line": line.strip(), "compileall": "OK" if sys.argv[2] == "0" else f"FAILED rc={sys.argv[2]}",
       "python": platform.python_version(), "platform": platform.platform(),
       "packages": {"scikit-learn": sklearn.__version__, "pandas": pandas.__version__, "numpy": numpy.__version__},
       "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": "python -m compileall -q src app run_app.py; pytest -q",
       "baseline_before_revision": "128 passed, 90 warnings in 28.76s"}
p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "revision_v2", "final_test_results.json")
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out["summary_line"], out["compileall"])
