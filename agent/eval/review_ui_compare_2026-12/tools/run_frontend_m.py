"""One MATLAB-path run: the ORIGINAL CNMFe_final_save.m with its own viewers
and merge code on a fresh session COPY, answered by the test doubles.

Usage:
  run_frontend_m.py <label> <session copy> <engine_orig> <doubles dir> <spec.json>
                    <snapshot dir> <out dir> [--pool N] [--interval S]

  label          name of the run (M1, M2, mini_M ...), used in file names
  session copy   a fresh copy of the session; refused when it already holds a
                 result, a checkpoint or a .review_ui folder (never run on a
                 copy twice)
  engine_orig    the scratch copy of the original script and its sources, its
                 cnmfe_scripts/cnmfe_manual_merge.m replaced by the merge double
  doubles dir    input.m, imfreehand.m, questdlg.m, acorn_double_stop.m
  snapshot dir   where the doubles save the set of each pass / merge step;
                 created here, must be empty, outside the session copy
  out dir        the MATLAB log, the sampler files and the run summary; outside
                 the session copy
  --pool N       open a process pool of N first (the mini-session check only;
                 never at full size: an open pool makes the background step
                 run serially)
  --interval S   seconds between memory samples (default 2)

The statement given to `matlab -batch` (no percent sign):
  addpath('<doubles>'); session_dir = '<copy>'; try; run('<engine_orig>/CNMFe_final_save.m');
  catch acorn_err; disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off')); exit(1); end; exit(0);

MATLAB is started without blocking; this program samples the process tree of
the launcher it started (by pid) until the launcher has ended and no process
of that tree is left, then prints the exit code, the [double] lines and the
end of the log.  It ends no process.  The one exception, as the brief allows:
with --stop-below GB (default 10) the tree this program started is ended when
free physical memory falls below that many GB, and the summary says so.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(HERE))
from local_config import MATLAB_EXE  # noqa: E402
from tree_sampler import TreeSampler, now, warm_up  # noqa: E402

GB = 1024.0 ** 3


def q(p) -> str:
    return str(p).replace("\\", "/").replace("'", "''")


def main(argv) -> int:
    args, opts = [], {}
    it = iter(argv)
    for a in it:
        if a in ("--pool", "--interval", "--stop-below"):
            opts[a] = next(it)
        else:
            args.append(a)
    if len(args) != 7:
        print(__doc__)
        return 2
    label = args[0]
    sd, root, doubles, spec, snap, out = (Path(a).resolve() for a in args[1:])
    pool = int(opts["--pool"]) if "--pool" in opts else 0
    interval = float(opts.get("--interval", 2.0))
    stop_below = float(opts.get("--stop-below", 10.0))

    for p, what in ((sd, "session copy"), (root, "engine root"), (doubles, "doubles folder")):
        if not p.is_dir():
            print(f"NOT A FOLDER ({what}): {p}")
            return 2
    if not spec.is_file():
        print(f"spec not found: {spec}")
        return 2
    for name in ("labels.mat", "review_checkpoint.mat", ".review_ui", "review_meta.txt"):
        if (sd / name).exists():
            print(f"REFUSED: {sd} already holds {name}; a copy is never run twice")
            return 2
    if not (sd / "review_neuron.mat").is_file():
        print(f"REFUSED: no review_neuron.mat in {sd}")
        return 2
    for p in (snap, out):
        if p == sd or sd in p.parents:
            print(f"REFUSED: {p} lies inside the session copy")
            return 2
    low = str(sd).lower()
    if low.startswith("d:\\julian_cnmfe") or "realpass_pnb106" in low or low.startswith("\\\\"):
        print("REFUSED: the session copy is in a protected place")
        return 2
    for name in ("input.m", "imfreehand.m", "questdlg.m", "acorn_double_stop.m"):
        if not (doubles / name).is_file():
            print(f"REFUSED: {name} missing in {doubles}")
            return 2
    merge = root / "cnmfe_scripts" / "cnmfe_manual_merge.m"
    if "TEST DOUBLE" not in merge.read_text(encoding="utf-8", errors="replace"):
        print(f"REFUSED: {merge} is not the merge double")
        return 2
    snap.mkdir(parents=True, exist_ok=True)
    if any(snap.iterdir()):
        print(f"REFUSED: the snapshot folder is not empty: {snap}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"matlab_{label}.log"
    summary = out / f"run_summary_{label}.txt"
    if log.exists() or summary.exists():
        print(f"REFUSED: {log} or {summary} exists already")
        return 2

    parts = []
    if pool:
        parts.append(f"parpool('Processes', {pool});")
    parts += [f"addpath('{q(doubles)}');", f"session_dir = '{q(sd)}';", "try;",
              f"run('{q(root / 'CNMFe_final_save.m')}');", "catch acorn_err;",
              "disp(getReport(acorn_err, 'extended', 'hyperlinks', 'off'));", "exit(1);",
              "end;", "exit(0);"]
    stmt = " ".join(parts)
    if "%" in stmt:
        print("a percent sign in the -batch statement")
        return 2
    env = dict(os.environ, ACORN_TEST_SPEC=str(spec), ACORN_TEST_SNAPDIR=str(snap))
    env.pop("ACORN_REVIEW_ENGINE_ROOT", None)

    lines = []

    def say(text=""):
        lines.append(text)
        print(text, flush=True)

    say(f"run {label}: MATLAB path (original script, real viewers, doubles)")
    say(f"session copy: {sd}")
    say(f"engine root:  {root}")
    say(f"doubles:      {doubles}")
    say(f"spec:         {spec}")
    say(f"snapshots:    {snap}")
    say(f"statement:    {stmt}")
    say(f"free physical memory before the launch: {psutil.virtual_memory().available / GB:.1f} GB")
    say(f"process listing warmed up in {warm_up():.1f} s")
    t0 = time.time()
    proc = subprocess.Popen([MATLAB_EXE, "-logfile", str(log), "-batch", stmt],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env=env)
    say(f"launched {now()}: launcher pid {proc.pid}")
    smp = TreeSampler(proc.pid, out, log_path=log, label=label)
    info = {"label": label, "launcher_pid": proc.pid, "started": now(), "session": str(sd),
            "log": str(log), "pool": pool}
    (out / f"run_info_{label}.json").write_text(json.dumps(info, indent=1), encoding="ascii")

    stopped_low = False
    next_sample = 0.0
    rc = None
    gone_since = None
    while True:
        smp.read_log()
        t = time.time()
        if t >= next_sample:
            row = smp.sample()
            next_sample = t + interval
            if row["free_phys_gb"] < stop_below and not stopped_low and proc.poll() is None:
                stopped_low = True
                smp.event(f"LOW MEMORY {row['free_phys_gb']} GB free: ending the tree of launcher "
                          f"pid {proc.pid}")
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               capture_output=True, text=True)
        if rc is None and proc.poll() is not None:
            rc = proc.returncode
            smp.event(f"EXIT launcher pid {proc.pid} exit code {rc}")
        if rc is not None:
            left = smp.alive_pids()
            if not left:
                break
            if gone_since is None:
                gone_since = time.time()
            if time.time() - gone_since > 300:
                smp.event(f"processes of the tree still alive 300 s after the launcher ended: {left}")
                break
        time.sleep(0.5)
    took = time.time() - t0
    smp.sample(note="after the run")
    left = smp.alive_pids()
    smp.close()

    say(f"launcher exit code: {rc}; run time {took:.0f} s ({took / 60:.1f} min); ended {now()}")
    if stopped_low:
        say(f"STOPPED BY THIS PROGRAM: free physical memory fell below {stop_below} GB")
    say(f"processes of this run's tree seen: {len(smp.seen)}; still alive now: {left}")
    say(f"free physical memory after the run: {psutil.virtual_memory().available / GB:.1f} GB")
    text = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
    say(f"log {log}: {len(text)} lines")
    say("---- [double] lines ----")
    for ln in text:
        if "[double]" in ln:
            say(ln)
    say("---- lines with warning / error / interrupted / not split ----")
    hits = [ln for ln in text if any(k in ln.lower() for k in
                                    ("warning", "error", "interrupted", "was not split",
                                     "was not trimmed", "skipped"))]
    for ln in hits:
        say(ln)
    say(f"({len(hits)} such line(s))")
    say("---- log tail ----")
    for ln in text[-16:]:
        say(ln)
    need = ["labels.mat", "review_meta.txt", "neuron.mat", "A.txt", "C.txt", "C_raw.txt",
            "S.txt", "C_df.txt", "Cnn.txt", "ROIs.jpg", "Coor.mat", "spatial_footprints.mat"]
    missing = [n for n in need if not (sd / n).is_file()]
    say(f"standard outputs present: {len(need) - len(missing)} of {len(need)}"
        + (f"; MISSING {missing}" if missing else ""))
    say(f"review_checkpoint.mat left: {(sd / 'review_checkpoint.mat').exists()}")
    say(f"snapshots written: {sorted(p.name for p in snap.iterdir())}")
    with open(summary, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if (rc == 0 and not left and not missing) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
