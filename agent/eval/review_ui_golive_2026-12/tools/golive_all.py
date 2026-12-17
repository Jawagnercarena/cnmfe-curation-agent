"""Go-live check of the script edit: every run and every comparison, in order,
one MATLAB at a time.

    golive_all.py <scratch> <mini session folder> <logs folder>

<scratch> is what golive_setup.py built.  Each run is golive_run.py; its
output goes to <logs>/<run name>.out.  The comparisons (compare_runs.m and
compare_merge_logs.m of review_engine/dev_tools, read-only) go to
<logs>/compare_all.log.

Runs (live = root_orig, the script as it is; edited = root_edit, the script
after go-live; MATLAB front end, REVIEW_UI unset, everywhere):

  g1 / g2     the full scripted review, live / edited, on fresh copies
  g3a         live, stopped at the first "Final Check" (checkpoint, stage 6)
  g3b / g3c   resumed from g3a's folder: edited / live
  g4e / g4o   "Start over" from g3a's folder: edited / live
  g5e / g5o   "Existing review found" -> Cancel, on g2's / g1's finished folder
  g6e / g6o   "Existing review found" -> Overwrite, the full review again
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "agent"))
from local_config import MATLAB_EXE  # noqa: E402

RUNS = [
    ("g1_orig_full", "orig", "full", None),
    ("g2_edit_full", "edit", "full", None),
    ("g3a_orig_stop", "orig", "stop", None),
    ("g3b_edit_resume", "edit", "resume", "g3a_orig_stop"),
    ("g3c_orig_resume", "orig", "resume", "g3a_orig_stop"),
    ("g4e_edit_startover", "edit", "startover", "g3a_orig_stop"),
    ("g4o_orig_startover", "orig", "startover", "g3a_orig_stop"),
    ("g5e_edit_cancel", "edit", "cancel", "g2_edit_full"),
    ("g5o_orig_cancel", "orig", "cancel", "g1_orig_full"),
    ("g6e_edit_overwrite", "edit", "overwrite", "g2_edit_full"),
    ("g6o_orig_overwrite", "orig", "overwrite", "g1_orig_full"),
]
PAIRS = [
    ("g1_orig_full", "g2_edit_full", "1. the full review: LIVE script vs EDITED script"),
    ("g3c_orig_resume", "g3b_edit_resume",
     "2. stopped by the live script at the first Final Check, then resumed: LIVE vs EDITED"),
    ("g1_orig_full", "g3b_edit_resume",
     "3. the uninterrupted live review vs stopped (live) and resumed (EDITED)"),
    ("g4o_orig_startover", "g4e_edit_startover", "4. Start over from the checkpoint: LIVE vs EDITED"),
    ("g1_orig_full", "g4e_edit_startover",
     "5. the uninterrupted live review vs Start over (EDITED)"),
    ("g6o_orig_overwrite", "g6e_edit_overwrite",
     "6. Overwrite an existing review: LIVE vs EDITED"),
]


def q(p):
    return str(p).replace("\\", "/").replace("'", "''")


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    scratch, mini, logs = (Path(a).resolve() for a in argv)
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, which, spec, src in RUNS:
        out = logs / f"{name}.out"
        if out.exists():
            print(f"REFUSED: {out} exists already")
            return 2
        cmd = [sys.executable, str(HERE / "golive_run.py"), str(scratch), name, which, spec, str(mini)]
        if src:
            cmd += ["--from", src]
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        out.write_text(p.stdout + ("\n---- stderr ----\n" + p.stderr if p.stderr.strip() else ""),
                       encoding="ascii", errors="replace")
        tail = [ln for ln in p.stdout.splitlines() if ln.startswith(("run_frontend exit", "session folder",
                                                                    "labels.mat", ".review_ui"))]
        print(f"{name} ({time.time() - t0:.0f} s): " + " | ".join(tail), flush=True)
        if p.returncode != 0:
            print(f"golive_run.py returned {p.returncode}; stopping")
            return 1
    dev = REPO / "review_engine" / "dev_tools"
    stmt = f"addpath('{q(dev)}');"
    for a, b, label in PAIRS:
        da, db = scratch / "runs" / a / mini.name, scratch / "runs" / b / mini.name
        stmt += (f" compare_runs('{q(da)}', '{q(db)}', '{q(scratch / 'root_orig')}', '{label} [A = {a}, B = {b}]');"
                 f" compare_merge_logs('{q(da)}', '{q(db)}', '{q(scratch / 'root_orig')}');")
    assert "%" not in stmt
    log = logs / "compare_all.log"
    p = subprocess.run([MATLAB_EXE, "-logfile", str(log), "-batch", stmt], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
    print(f"comparisons: MATLAB exit code {p.returncode}; log {log}; total {time.time() - t0:.0f} s")
    return 0 if p.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
