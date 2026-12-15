"""Red team 2026-12: one real-MATLAB run of the review on a fresh COPY of a mini
session, in scratch.  One MATLAB at a time; waits until the worker is gone.

  rt_run.py window   <name> <engine_root> <spec.json>   [--session DIR] [--resume-from RUN]
        the edited script as the review window's engine, answered by
        agent/review_ui/scripted.ScriptedReviewer (no window)
  rt_run.py frontend <name> <root> <matlab_spec.json>   [--session DIR] [--resume-from RUN]
        the ORIGINAL script with its MATLAB dialogs and viewers, answered by the
        test doubles in <scratch>/doubles (input, questdlg, imfreehand)

The run folder is <scratch>/runs/<name>/<session name>/ ; --resume-from RUN starts
from a copy of an earlier run's folder instead of a fresh copy of the session.
Scratch root: env RT_SCRATCH.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]
sys.path.insert(0, str(AGENT))
from local_config import MATLAB_EXE  # noqa: E402
from review_ui import engine, protocol  # noqa: E402
from review_ui.scripted import ScriptedReviewer, ScriptError  # noqa: E402

S = Path(os.environ["RT_SCRATCH"])
mode, name, root, spec_path = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
opts = sys.argv[5:]
src = Path(opts[opts.index("--session") + 1]) if "--session" in opts else S / "sessions" / "mini_pnb106_a"
resume = opts[opts.index("--resume-from") + 1] if "--resume-from" in opts else None
pool = int(opts[opts.index("--pool") + 1]) if "--pool" in opts else 4
sname = src.name
run_dir = S / "runs" / name
sd = run_dir / sname
if run_dir.exists():
    raise SystemExit(f"{run_dir} exists; use a new run name")
if resume:
    shutil.copytree(S / "runs" / resume / sname, sd)
else:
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
if mode == "window":
    spec = json.loads(spec_path.read_text())
    run = engine.launch(sd, engine_root=root, pool=pool, grace=120)
    print("launched: launcher pid", run["proc"].pid, "log", run["log"].name, flush=True)
    rev = ScriptedReviewer(sd, spec)
    ok, err = False, None
    try:
        ok = rev.run(alive=lambda: run["proc"].poll() is None, timeout=1800)
    except ScriptError as exc:          # the script ran out: stop the engine, keep its checkpoint
        err = str(exc)
        print("  [scripted] STOP:", err, "->", engine.stop(sd), flush=True)
    try:
        rc = run["proc"].wait(timeout=600)
    except Exception:
        rc = None
        engine.kill_launched(run["proc"])
    print(f"done request seen: {ok}; launcher exit code: {rc}; {time.time() - t0:.0f} s")
    print("questions answered:", rev.n_ask, "of", len(rev.answers), "| passes:", rev.n_pass,
          "of", len(rev.passes), "| merges:", rev.n_merge)
    log = run["log"]
else:
    doubles = S / "doubles"
    log = run_dir / "frontend.log"

    def q(p):
        return str(p).replace("\\", "/").replace("'", "''")

    stmt = " ".join([f"parpool('Processes', {pool});", f"addpath('{q(doubles)}');",
                     f"session_dir = '{q(sd)}';", "try;",
                     f"run('{q(root / 'CNMFe_final_save.m')}');", "catch acorn_err;",
                     "disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off'));", "exit(1);",
                     "end;", "exit(0);"])
    assert "%" not in stmt
    env = dict(os.environ, ACORN_TEST_SPEC=str(spec_path))
    p = subprocess.run([MATLAB_EXE, "-logfile", str(log), "-batch", stmt],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, env=env, timeout=3000)
    rc = p.returncode
    print(f"MATLAB front-end run: exit code {rc}, {time.time() - t0:.0f} s")

# the worker has to be gone before anything else starts
for _ in range(120):
    left = [p for p in matlab_pids() if p not in before]
    if not left:
        break
    time.sleep(1)
print("MATLAB processes left over from this run:", left)
lines = log.read_text(errors="replace").splitlines()
print(f"log {log} : {len(lines)} lines; [rng] {sum('[rng]' in ln for ln in lines)}, "
      f"[delete] {sum('[delete]' in ln for ln in lines)}, [order] {sum('[order]' in ln for ln in lines)}")
print("---- log tail ----")
print("\n".join(lines[-12:]))
