"""Memory and time of one full-size run, from the files tree_sampler.py wrote.

Usage: summarize_run.py <label> <sampler folder of the run> <out_txt>

Read-only; the output file must not exist.  The folder holds one sampler CSV,
one stamped copy of the MATLAB log and one events file.

Prints: the sampling itself (rows, gaps); the highest private bytes and working
set of the run's process tree, the lowest free physical memory and the highest
commit charge, each with its time; the run time; the same peaks per phase, the
phases being cut at marker lines of the MATLAB log (time = when the sampler
first saw the line, so good to about one polling step); the tree while it sat
in pass 1 and from the moment the process pool was up; and the script's own
timer lines.  Everything is what the sampler measured at its interval: a spike
between two samples is not in it.
"""
import csv
import re
import sys
from pathlib import Path

MARKERS = [
    (r"Loading agent pre-curated neurons", "start (review set loaded)"),
    (r"Loading full-resolution data", "movie load"),
    (r"Loading pre-computed background weights", "background step"),
    (r"Background reconstructed", "between background and pass 1"),
    (r"pass 1 \(footprint|viewer pass 1 \(", "pass 1 (footprint, 104)"),
    (r"--- Intermediate update", "intermediate update"),
    (r"Intermediate update done", "after the intermediate update"),
    (r"merge step 4 \(|merge step 1 \(request", "merge step (request 4)"),
    (r"--- Post-merge update", "update after merge step 4"),
    (r"--- STEP 2: Video inspection", "video pass (request 5)"),
    (r"merge step 8 \(|merge step 2 \(request", "merge step (request 8)"),
    (r"--- Updating spatial & temporal components on curated set", "final update"),
    (r"pass 10 \(footprint|viewer pass 3 \(", "final-check pass (request 10)"),
    (r"^Updating components\.\.\.", "update after the final-check delete"),
    (r"Saving keep/delete labels", "labels and save"),
    (r"=== Done\.", "after 'Done'"),
]
TIMERS = [r"residual Y-A\*C", r"demean \+ downsample", r"transpose to time-major", r"ring gather",
          r"upsample \+ Ysignal", r"Background reconstructed", r"update done", r"Update done",
          r"thread pool", r"SERIAL", r"Starting parallel pool", r"Connected to parallel pool",
          r"Parallel pool using", r"neurons will be merged", r"Neurons remaining",
          r"Labels:", r"Motion deletes:", r"=== Done\."]


def main(argv) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    label, folder, out = argv[0], Path(argv[1]).resolve(), Path(argv[2]).resolve()
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    csvs = sorted(folder.glob("sampler_*.csv"))
    logs = sorted(folder.glob("log_stamped_*.txt"))
    evs = sorted(folder.glob("events_*.txt"))
    if len(csvs) != 1 or len(logs) != 1 or len(evs) != 1:
        print(f"expected one sampler csv, one stamped log and one events file in {folder}")
        return 2
    with open(csvs[0], "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    stamped = []
    for ln in logs[0].read_text(encoding="utf-8", errors="replace").splitlines():
        if len(ln) >= 21 and ln[4] == "-" and ln[13] == ":":
            t, _, rest = ln.partition("  ")
            stamped.append((t, rest))
    events = evs[0].read_text(encoding="utf-8", errors="replace").splitlines()
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    def f(row, key):
        try:
            return float(row[key])
        except (KeyError, ValueError):
            return float("nan")

    def peak(sel, key, fn=max):
        vals = [(f(r, key), r["time"][11:]) for r in sel if f(r, key) == f(r, key)]
        return fn(vals) if vals else (float("nan"), "n/a")

    say(f"=== run {label}: memory and time ===")
    say(f"sampler file: {csvs[0].name}; rows {len(rows)}: {rows[0]['time']} .. {rows[-1]['time']}")
    gaps = [f(rows[i], "epoch") - f(rows[i - 1], "epoch") for i in range(1, len(rows))]
    say(f"interval between rows: median {sorted(gaps)[len(gaps) // 2]:.1f} s, longest "
        f"{max(gaps):.1f} s, rows more than 5 s apart: {sum(g > 5 for g in gaps)}")
    live = [r for r in rows if f(r, "tree_n") > 0]
    for key, name, unit in (("tree_private_gb", "highest private bytes, process tree", "GB"),
                            ("tree_ws_gb", "highest working set, process tree", "GB"),
                            ("top_private_gb", "highest private bytes, largest single process", "GB"),
                            ("tree_n", "most processes in the tree", ""),
                            ("tree_cores_busy", "most cores busy (CPU s per s)", ""),
                            ("commit_gb", "highest commit charge of the machine", "GB")):
        v, t = peak(live, key)
        say(f"{name}: {v:g} {unit} at {t}")
    v, t = peak(rows, "free_phys_gb", min)
    say(f"lowest free physical memory: {v:g} GB at {t} (first row {f(rows[0], 'free_phys_gb'):g} GB, "
        f"last row {f(rows[-1], 'free_phys_gb'):g} GB)")
    say(f"CPU seconds of the tree, last row with a live process: {f(live[-1], 'tree_cpu_s'):g}")
    root = next((e for e in events if "ROOT pid" in e), "")
    ext = next((e for e in events if "EXIT launcher" in e), "")
    say(f"launch: {root[:19]}; {ext[21:] if ext else 'no EXIT line'} at {ext[:19]}")
    if root and ext:
        import time as _t
        t0 = _t.mktime(_t.strptime(root[:19], "%Y-%m-%d %H:%M:%S"))
        t1 = _t.mktime(_t.strptime(ext[:19], "%Y-%m-%d %H:%M:%S"))
        say(f"run time, launch to the launcher's exit: {t1 - t0:.0f} s ({(t1 - t0) / 60:.1f} min)")

    # phases
    marks = []
    used = set()
    for t, text in stamped:
        for k, (pat, name) in enumerate(MARKERS):
            if k not in used and re.search(pat, text):
                used.add(k)
                marks.append((t[:21], name))
                break
    say("")
    say("== phases (cut where the sampler first saw the marker line of the MATLAB log)")
    say("from        to          seconds  phase                                  rows  priv_max  "
        "priv_min  ws_max  free_min  procs  cores_max")
    day = rows[0]["time"][:10]
    bounds = [m[0] for m in marks] + [rows[-1]["time"] + ".9"]

    def secs(a, b):
        import time as _t

        def ep(x):
            base = _t.mktime(_t.strptime(x[:19], "%Y-%m-%d %H:%M:%S"))
            return base + (float("0" + x[19:]) if len(x) > 19 else 0.0)
        return ep(b) - ep(a)

    pre = [r for r in rows if r["time"] < marks[0][0][:19]] if marks else rows
    if pre:
        say(f"{rows[0]['time'][11:]:10s}  {marks[0][0][11:] if marks else '':10s}  "
            f"{secs(rows[0]['time'], marks[0][0]) if marks else 0:7.1f}  "
            f"{'MATLAB start-up':38s} {len(pre):4d}  {peak(pre, 'tree_private_gb')[0]:8.2f}  "
            f"{peak(pre, 'tree_private_gb', min)[0]:8.2f}  {peak(pre, 'tree_ws_gb')[0]:6.2f}  "
            f"{peak(pre, 'free_phys_gb', min)[0]:8.2f}  {peak(pre, 'tree_n')[0]:5.0f}  "
            f"{peak(pre, 'tree_cores_busy')[0]:9.2f}")
    for k, (t, name) in enumerate(marks):
        sel = [r for r in rows if bounds[k][:19] <= r["time"] < bounds[k + 1][:19]]
        dur = secs(t, bounds[k + 1])
        if not sel:
            say(f"{t[11:]:10s}  {bounds[k + 1][11:21]:10s}  {dur:7.1f}  {name:38s}    0  "
                f"(no sample fell inside)")
            continue
        say(f"{t[11:]:10s}  {bounds[k + 1][11:21]:10s}  {dur:7.1f}  {name:38s} {len(sel):4d}  "
            f"{peak(sel, 'tree_private_gb')[0]:8.2f}  {peak(sel, 'tree_private_gb', min)[0]:8.2f}  "
            f"{peak(sel, 'tree_ws_gb')[0]:6.2f}  {peak(sel, 'free_phys_gb', min)[0]:8.2f}  "
            f"{peak(sel, 'tree_n')[0]:5.0f}  {peak(sel, 'tree_cores_busy')[0]:9.2f}")
    say(f"markers not found in the log: "
        f"{[name for k, (pat, name) in enumerate(MARKERS) if k not in used] or 'none'}")

    # the pool
    pool_rows = [r for r in rows if f(r, "tree_n") >= 10]
    say("")
    if pool_rows:
        after = [r for r in rows if r["time"] >= pool_rows[0]["time"] and f(r, "tree_n") > 0]
        say(f"process pool: first row with 10 or more processes at {pool_rows[0]['time'][11:]}; "
            f"from then on: most processes {peak(after, 'tree_n')[0]:.0f}, highest private bytes "
            f"{peak(after, 'tree_private_gb')[0]:.2f} GB at {peak(after, 'tree_private_gb')[1]}, "
            f"highest working set {peak(after, 'tree_ws_gb')[0]:.2f} GB, lowest free physical "
            f"memory {peak(after, 'free_phys_gb', min)[0]:.2f} GB")
        before = [r for r in rows if r["time"] < pool_rows[0]["time"] and f(r, "tree_n") > 0]
        say(f"before the pool: highest private bytes {peak(before, 'tree_private_gb')[0]:.2f} GB at "
            f"{peak(before, 'tree_private_gb')[1]}, highest working set "
            f"{peak(before, 'tree_ws_gb')[0]:.2f} GB at {peak(before, 'tree_ws_gb')[1]}")
    else:
        say("process pool: no row with 10 or more processes")

    say("")
    say("== the script's own timers and pool lines (time = when the sampler saw the line)")
    for t, text in stamped:
        if any(re.search(p, text) for p in TIMERS):
            say(f"  {t[11:21]:10s}  {text.strip()[:150]}")
    say("")
    say("== requests / exits (events file)")
    for e in events:
        if any(k in e for k in ("REQUEST", "EXIT", "LOW MEMORY", "ROOT")):
            say("  " + e[11:160])
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
