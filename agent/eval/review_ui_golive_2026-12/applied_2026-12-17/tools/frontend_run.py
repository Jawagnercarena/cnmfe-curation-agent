"""Scratch driver: ONE scripted review with the MATLAB front end (REVIEW_UI unset)
from a given root -- a scratch root, or the checkout itself -- on a fresh copy of
the mini session.  The spec must take no merge step when the root is the
checkout: the merge figure's test double lives only in scratch roots.
One MATLAB at a time; waits until its worker is gone.
Usage: frontend_run.py <repo> <scratch> <run name> <root> <doubles dir> <spec.json> <mini session>"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

repo, scratch, name, root, doubles, spec, mini = (Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
                                                  sys.argv[3], Path(sys.argv[4]).resolve(),
                                                  Path(sys.argv[5]).resolve(), Path(sys.argv[6]).resolve(),
                                                  Path(sys.argv[7]).resolve())
run_frontend = repo / "review_engine" / "dev_tools" / "run_frontend.py"
answers = json.loads(spec.read_text())["answers"]
assert not any(t in ("Pre-Video Merge", "Manual Merge") and a == "Yes" for t, a in answers)
assert not any(a == "Merge neurons" for _, a in answers)
for p in (root / "CNMFe_final_save.m", doubles / "questdlg.m", run_frontend):
    assert p.is_file(), p
run_dir = scratch / "runs" / name
sd = run_dir / mini.name
if run_dir.exists():
    raise SystemExit(f"{run_dir} exists; use a new run name")
sd.mkdir(parents=True)
for f in mini.iterdir():
    if f.is_file() and f.name != "mini_truth.mat":
        shutil.copy2(f, sd / f.name)
print(f"run {name}: root {root}, spec {spec.name}, on a fresh copy of {mini.name}")


def matlab_pids():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq MATLAB.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    return sorted(int(ln.split('","')[1]) for ln in out.splitlines() if ln.startswith('"MATLAB'))


before = matlab_pids()
t0 = time.time()
p = subprocess.run([sys.executable, str(run_frontend), str(repo / "agent"), str(sd), str(root),
                    str(doubles), str(spec), "4"], capture_output=True, text=True,
                   stdin=subprocess.DEVNULL, timeout=3300)
print(p.stdout.rstrip())
if p.stderr.strip():
    print("---- stderr ----")
    print(p.stderr[-2000:])
left = []
for _ in range(120):
    left = [q for q in matlab_pids() if q not in before]
    if not left:
        break
    time.sleep(1)
log = run_dir / "frontend.log"
text = log.read_text(errors="replace").splitlines() if log.is_file() else []
odd = [ln for ln in text if any(k in ln.lower() for k in
                                ("was not split", "was not trimmed", "[warning]", "testdouble", "error"))]
meta = sd / "review_meta.txt"
meta_text = meta.read_text(encoding="utf-8", errors="replace") if meta.is_file() else ""
print("---- what the run left ----")
print(f"run_frontend exit code {p.returncode}; {time.time() - t0:.0f} s; MATLAB left over: {left}")
print(f"labels.mat: {(sd / 'labels.mat').is_file()}; neuron.mat: {(sd / 'neuron.mat').is_file()}; "
      f"review_checkpoint.mat: {(sd / 'review_checkpoint.mat').is_file()}; merge logs: "
      f"{len(list(sd.glob('merge_log_*.mat')))}")
print(f".review_ui folder: {(sd / '.review_ui').exists()}; 'ui:' line in review_meta.txt: "
      f"{any(ln.startswith('ui:') for ln in meta_text.splitlines())}")
print(f"log lines with 'was not split' / 'was not trimmed' / [WARNING] / TESTDOUBLE / error: {len(odd)}")
for ln in odd[:12]:
    print("   " + ln.strip()[:200])
