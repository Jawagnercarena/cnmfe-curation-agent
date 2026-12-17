"""Scratch driver: one real-MATLAB review of a fresh COPY of a mini session through
the REAL review window, hidden and on autopilot, with NO --engine-root: the engine
is the checkout itself (the live CNMFe_final_save.m, after the script edit was
applied).  One MATLAB at a time; waits until its worker is gone.
Usage: gui_run_repo.py <agent dir> <scratch root> <run name> <spec.json> <session dir>"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

agent, S, name, spec, src = (Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]),
                             Path(sys.argv[5]))
assert "ACORN_REVIEW_ENGINE_ROOT" not in os.environ, "ACORN_REVIEW_ENGINE_ROOT is set"
run_dir = S / "runs" / name
sd = run_dir / src.name
if run_dir.exists():
    raise SystemExit(f"{run_dir} exists; use a new run name")
sd.mkdir(parents=True)
for f in src.iterdir():
    if f.is_file() and f.name != "mini_truth.mat":
        shutil.copy2(f, sd / f.name)


def matlab_pids():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq MATLAB.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return sorted(int(ln.split('","')[1]) for ln in out.splitlines() if ln.startswith('"MATLAB'))


before = matlab_pids()
t0 = time.time()
report = run_dir / "report.txt"
p = subprocess.run([sys.executable, str(agent / "review_gui.py"), "review", str(sd),
                    "--pool", "4", "--no-field-scan",
                    "--autopilot", str(spec), "--report", str(report)],
                   capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=2400)
print(p.stdout)
if p.stderr.strip():
    print("---- stderr ----")
    print(p.stderr[-3000:])
print(f"window exit code {p.returncode}; {time.time() - t0:.0f} s")
left = []
for _ in range(120):
    left = [q for q in matlab_pids() if q not in before]
    if not left:
        break
    time.sleep(1)
print("MATLAB processes left over from this run:", left)
