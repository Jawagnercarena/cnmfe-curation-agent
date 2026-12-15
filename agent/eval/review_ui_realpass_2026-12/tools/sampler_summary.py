"""Summarise the sampler CSV of the real review pass.

Usage: sampler_summary.py <sampler csv> <out_txt> [HH:MM:SS=label ...]

Read-only on the CSV.  The output file must not exist.  Each extra argument
starts a phase at that time of day (same date as the first row); the summary
gives the peaks per phase.  All values are what the sampler measured at its
interval: a spike between two samples is not in them.
"""
import csv
import sys
from pathlib import Path


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    src = Path(argv[0])
    out = Path(argv[1])
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    marks = []
    for a in argv[2:]:
        t, label = a.split("=", 1)
        marks.append((t, label))
    marks.sort()
    with open(src, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    def f(row, key):
        try:
            return float(row[key])
        except (KeyError, ValueError):
            return float("nan")

    say(f"sampler file: {src}")
    say(f"rows {len(rows)}: {rows[0]['time']} .. {rows[-1]['time']}")
    gaps = [f(rows[i], "epoch") - f(rows[i - 1], "epoch") for i in range(1, len(rows))]
    say(f"interval between rows: median {sorted(gaps)[len(gaps) // 2]:.1f} s, "
        f"longest {max(gaps):.1f} s, rows more than 15 s apart: {sum(g > 15 for g in gaps)}")
    eng = [r for r in rows if r["engine_alive"] == "1"]
    win = [r for r in rows if r["window_alive"] == "1"]
    say(f"rows with the engine alive: {len(eng)} ({eng[0]['time']} .. {eng[-1]['time']}); "
        f"with the window alive: {len(win)} ({win[0]['time']} .. {win[-1]['time']})")

    def peak(sel, key, fn=max):
        vals = [(f(r, key), r["time"]) for r in sel if f(r, key) == f(r, key)]
        return fn(vals) if vals else (float("nan"), "n/a")

    say("")
    say("== whole run")
    for key, label in (("tree_ws_gb", "engine tree working set"),
                       ("tree_private_gb", "engine tree private bytes"),
                       ("tree_n", "processes in the engine tree"),
                       ("tree_threads", "threads in the engine tree"),
                       ("tree_cores_busy", "engine tree cores busy (CPU s per s)")):
        v, t = peak(eng, key)
        say(f"peak {label}: {v:g} at {t}")
    for key, label in (("window_ws_gb", "window working set"),
                       ("window_private_gb", "window private bytes")):
        v, t = peak(win, key)
        say(f"peak {label}: {v:g} GB at {t}")
    v, t = peak(rows, "free_phys_gb", min)
    say(f"lowest free physical memory: {v:g} GB at {t}")
    v, t = peak(rows, "commit_gb")
    say(f"highest commit charge: {v:g} GB at {t} (limit {f(rows[0], 'commit_limit_gb'):g} GB)")
    say(f"engine tree CPU seconds, last row with the engine alive: {f(eng[-1], 'tree_cpu_s'):g}")
    say(f"window CPU seconds, last row with the window alive: {f(win[-1], 'window_cpu_s'):g}")

    if marks:
        say("")
        say("== per phase (peaks; free memory is the lowest value)")
        say("from      to        phase                                   rows  tree_ws  tree_priv  "
            "free_min  cores_max  procs_max  win_ws")
        day = rows[0]["time"][:10]
        bounds = [f"{day} {t}" for t, _ in marks] + ["9999"]
        for k, (t, label) in enumerate(marks):
            sel = [r for r in rows if bounds[k] <= r["time"] < bounds[k + 1]]
            if not sel:
                say(f"{t}  {'':8s}  {label:<38s}  no rows")
                continue
            say(f"{t}  {sel[-1]['time'][11:]}  {label:<38s}  {len(sel):4d}  "
                f"{peak(sel, 'tree_ws_gb')[0]:7.2f}  {peak(sel, 'tree_private_gb')[0]:9.2f}  "
                f"{peak(sel, 'free_phys_gb', min)[0]:8.2f}  {peak(sel, 'tree_cores_busy')[0]:9.2f}  "
                f"{peak(sel, 'tree_n')[0]:9.0f}  {peak(sel, 'window_ws_gb')[0]:6.2f}")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
