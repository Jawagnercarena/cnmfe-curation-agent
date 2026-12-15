"""Wait, read-only, for the next thing worth looking at in the real pass.

Usage: wait_for.py <scratch session> <real session> [--until engine|request]
                   [--kinds pass,merge,ask,done] [--after N] [--max-min M]

Polls every 3 s and ends, with one block of text, on the FIRST of:
  ENGINE_STARTED   (--until engine) engine.json of the current lock names a
                   live MATLAB process
  REQUEST          (--until request, default) a request file numbered above
                   --after (default 0) whose kind is in --kinds exists
  ENGINE_GONE      an engine this program saw alive is no longer running
  WINDOW_ERROR     a window log gained a line holding "WINDOW ERROR"
  REAL_TOUCHED     the REAL session folder gained .review_ui, labels.mat,
                   review_checkpoint.mat or review_assigned.txt
  TIMEOUT          --max-min minutes (default 240) went by

It opens files for reading and queries processes; it writes nothing, sends no
signal and ends no process.
"""
import json
import re
import sys
import time
from pathlib import Path

import psutil

MARKERS = (".review_ui", "labels.mat", "review_checkpoint.mat", "review_assigned.txt")
REQ_RE = re.compile(r"^req_(\d+)\.json$")
REP_RE = re.compile(r"^rep_(\d+)\.mat$")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def opt(argv, name, default):
    return argv[argv.index(name) + 1] if name in argv else default


def tail(path: Path, n: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(not readable)"
    return "\n".join("    " + ln for ln in text.splitlines()[-n:])


def main(argv) -> int:
    session, real = Path(argv[0]), Path(argv[1])
    until = opt(argv, "--until", "request")
    kinds = set(opt(argv, "--kinds", "pass,merge,ask,done").split(","))
    after = int(opt(argv, "--after", "0"))
    max_s = float(opt(argv, "--max-min", "240")) * 60
    ui = session / ".review_ui"
    t0 = time.time()
    saw_alive = None
    win_pos = {}
    if ui.is_dir():
        for p in ui.glob("window_*.log"):
            try:
                win_pos[p.name] = p.stat().st_size
            except OSError:
                pass

    def state():
        lines = [f"time {time.strftime('%Y-%m-%d %H:%M:%S')}"]
        lck = read_json(ui / "lock.json")
        eng = read_json(ui / "engine.json")
        if lck:
            lines.append("lock: " + ", ".join(f"{k}={lck.get(k)}" for k in
                                             ("created", "window_pid", "session",
                                              "engine_root", "log")))
        if eng:
            lines.append("engine: " + ", ".join(f"{k}={eng.get(k)}" for k in
                                               ("pid", "release", "started"))
                         + f", token matches lock: {bool(lck and eng.get('token') == lck.get('token'))}")
        if ui.is_dir():
            reqs = sorted(int(m.group(1)) for m in map(REQ_RE.match, (p.name for p in ui.iterdir())) if m)
            reps = sorted(int(m.group(1)) for m in map(REP_RE.match, (p.name for p in ui.iterdir())) if m)
            lines.append(f"requests {reqs[-1] if reqs else 0}, replies {reps[-1] if reps else 0}")
            if lck and lck.get("log"):
                lines.append(f"engine log tail ({lck.get('log')}):")
                lines.append(tail(ui / lck["log"], 12))
        return "\n".join(lines)

    while True:
        # the real session folder must stay as it is
        hit = [m for m in MARKERS if (real / m).exists()]
        if hit:
            print(f"REAL_TOUCHED: the real session folder now holds {hit}\n{state()}")
            return 5
        lck = read_json(ui / "lock.json") if ui.is_dir() else None
        eng = read_json(ui / "engine.json") if ui.is_dir() else None
        alive = False
        pid = None
        if lck and eng and eng.get("token") == lck.get("token"):
            try:
                pid = int(eng.get("pid"))
                pr = psutil.Process(pid)
                alive = (pr.name().lower().startswith("matlab")
                         and pr.create_time() >= (ui / "lock.json").stat().st_mtime - 5)
            except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError, ValueError, OSError):
                alive = False
        if alive:
            saw_alive = pid
            if until == "engine":
                print(f"ENGINE_STARTED: MATLAB pid {pid}\n{state()}")
                return 0
        # requests
        if until == "request" and ui.is_dir():
            for p in sorted(ui.iterdir()):
                m = REQ_RE.match(p.name)
                if not m or int(m.group(1)) <= after:
                    continue
                rq = read_json(p)
                if rq and rq.get("kind") in kinds and (not lck or rq.get("token") in (None, lck.get("token"))):
                    desc = ", ".join(f"{k}={rq.get(k)}" for k in ("seq", "kind", "key", "view", "n")
                                     if rq.get(k) is not None)
                    mt = time.strftime("%H:%M:%S", time.localtime(p.stat().st_mtime))
                    print(f"REQUEST: {p.name} written {mt}: {desc}\n{state()}")
                    return 0
        # window errors
        if ui.is_dir():
            for p in ui.glob("window_*.log"):
                try:
                    size = p.stat().st_size
                    start = win_pos.get(p.name, 0)
                    if size > start:
                        with open(p, "rb") as fh:
                            fh.seek(start)
                            new = fh.read().decode("utf-8", errors="replace")
                        cut = new.rfind("\n") + 1          # complete lines only
                        win_pos[p.name] = start + len(new[:cut].encode("utf-8", errors="replace"))
                        bad = [ln for ln in new[:cut].splitlines() if "WINDOW ERROR" in ln]
                        if bad:
                            print(f"WINDOW_ERROR in {p.name}:\n" + "\n".join("    " + b for b in bad)
                                  + f"\n{state()}")
                            return 4
                except OSError:
                    pass
        if saw_alive is not None and not alive:
            print(f"ENGINE_GONE: MATLAB pid {saw_alive} is no longer running\n{state()}")
            return 3
        if time.time() - t0 > max_s:
            print(f"TIMEOUT after {max_s / 60:.0f} min\n{state()}")
            return 6
        time.sleep(3)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
