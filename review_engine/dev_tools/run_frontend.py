"""Scratch driver: run CNMFe_final_save.m with its MATLAB front end (dialogs and
viewers) on a session COPY, answered by the test doubles (questdlg, input,
imfreehand on the path; the merge figure replaced in the root's scratch copy).
No window, no REVIEW_UI.
Usage: run_frontend.py <agent_dir> <session_dir> <root> <doubles_dir> <matlab_spec.json> [pool]"""
import os
import subprocess
import sys
import time
from pathlib import Path

agent, sd, root, doubles, spec = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
pool = int(sys.argv[6]) if len(sys.argv) > 6 else 4
sys.path.insert(0, agent)
from local_config import MATLAB_EXE  # noqa: E402


def q(p):
    return str(p).replace("\\", "/").replace("'", "''")


log = sd.parent / "frontend.log"
stmt = " ".join([
    f"parpool('Processes', {pool});",
    f"addpath('{q(doubles)}');",
    f"session_dir = '{q(sd)}';",
    "try;",
    f"run('{q(root / 'CNMFe_final_save.m')}');",
    "catch acorn_err;",
    "disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off'));",
    "exit(1);",
    "end;",
    "exit(0);",
])
assert "%" not in stmt
env = dict(os.environ, ACORN_TEST_SPEC=str(spec))
t0 = time.time()
p = subprocess.run([MATLAB_EXE, "-logfile", str(log), "-batch", stmt], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=3000)
print(f"MATLAB front-end run: exit code {p.returncode}, {time.time() - t0:.0f} s, log {log}")
lines = log.read_text(errors="replace").splitlines()
print("---- [double] lines ----")
print("\n".join(ln for ln in lines if "[double]" in ln))
print("---- log tail ----")
print("\n".join(lines[-14:]))
sys.exit(0 if p.returncode == 0 else 1)
