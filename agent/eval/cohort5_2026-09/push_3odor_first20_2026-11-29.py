"""
push_3odor_first20_2026-11-29.py -- wait until the first 20 sessions of the
2026-11-29 3odor batch have been curated by the vCA1 watcher, then push them
to Taylor (user decision 2026-11-29: all 3odor goes to Taylor for now).

OPERATOR-RUN.  A real run writes to the lab server, through
agent/push_review_bundle.py and nothing else: copy-only into
outbox/Taylor/vCA1/3odor/<session>/, the session tif once into
X:\\Jeremy\\for CNMFe, and the retro red-guide hook for these pnb* sessions.
This script itself never touches the server except to READ that the outbox
folder is there.  Claude runs it only with --status or --dry-run.

The 20 sessions are named below, frozen: the first 20 the watcher takes, in its
order (it lists the task folder alphabetically and runs one at a time; the
batch started 2026-11-29 20:20:47 with 092326-pnb102).  No "--all": a session
outside the list is never pushed by this script.

State of each session, read from its folder (read-only):
  PENDING   the tif is still loose in the task folder
  RUNNING   the watcher is on it (or has not logged "Processing started")
  READY     "[AGENT] Ready." logged after the last "Processing started", the
            review set is complete (ROIs_candidates.jpg, review_neuron.mat,
            review_report.pdf, no ROIs.jpg) -> will be pushed
  HOLD      curator error / passthrough set, or Ready logged with an
            incomplete review set -> NOT pushed, look at it first
  FAILED    a "failed" line after the last start, or the watcher has started a
            later session without logging Ready for this one -> NOT pushed
  OUT       already has review_assigned.txt -> NOT pushed again
  REVIEWED  has ROIs.jpg -> NOT pushed
The script waits until every session is READY / HOLD / FAILED / OUT / REVIEWED
(with --now it acts on the READY ones at once), checks the outbox and X: again,
then pushes the READY ones one at a time, re-checking each just before its
push, and prints a summary.  A session that is not pushed is listed with the
reason; push it by hand after looking at it.

  python push_3odor_first20_2026-11-29.py --status       (read-only table, exits)
  python push_3odor_first20_2026-11-29.py --dry-run --now (push --dry-run for READY)
  python push_3odor_first20_2026-11-29.py                (operator: wait, then push)

Start it once, in a console where X: is mapped (the red-guide hook reads X:),
with the valence python by full path.  Ctrl-C while waiting stops it with
nothing pushed.  A log is appended to push_3odor_first20_2026-11-29.log next to
this file (not with --status).  Nothing in this file deletes or moves anything.
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

AGENT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT))
from local_config import (DATA_PARENT, EXCHANGE_ROOT, PYTHON_EXE,   # noqa: E402
                          REPO_ROOT, RETRO_GUIDE_BUILD, RETRO_RESULTS)
from review_prep import read_assignment                              # noqa: E402

AREA = "vCA1"
TASK = "3odor"
ASSIGNEE = "Taylor"
PUSH_SCRIPT = AGENT / "push_review_bundle.py"
LOG_FILE = Path(__file__).with_suffix(".log")
POLL_SECS = 600
STALL_HOURS = 6.0
X_DRIVE = Path("X:/")

SESSIONS = [
    "AVG5x-TSeries-092326-pnb102-475um-3z-001",
    "AVG5x-TSeries-092326-pnb104-474um-3z-000",
    "AVG5x-TSeries-092326-pnb105-420um-35z-000",
    "AVG5x-TSeries-092326-pnb106-230um-4z-000",
    "AVG5x-TSeries-092326-pnb109-360um-25z-000",
    "AVG5x-TSeries-092326-pnb99-398um-3z-000",
    "AVG5x-TSeries-092426-pnb102-470um-3z-000",
    "AVG5x-TSeries-092426-pnb104-470um-3z-000",
    "AVG5x-TSeries-092426-pnb105-404um-35z-001",
    "AVG5x-TSeries-092426-pnb106-207um-4z-000",
    "AVG5x-TSeries-092426-pnb109-351um-25z-000",
    "AVG5x-TSeries-092426-pnb99-396um-3z-000",
    "AVG5x-TSeries-092926-pnb104-497um-3z-000",
    "AVG5x-TSeries-092926-pnb106-257um-4z-000",
    "AVG5x-TSeries-093026-pnb102-600um-3z-000",
    "AVG5x-TSeries-093026-pnb104-521um-3z-000",
    "AVG5x-TSeries-093026-pnb105-340um-35z-000",
    "AVG5x-TSeries-093026-pnb106-288um-4z-000",
    "AVG5x-TSeries-093026-pnb99-312um-3z-000",
    "AVG5x-TSeries-100126-pnb102-680um-3z-000",
]

START_LINE = "[AGENT] Processing started"
READY_LINE = "[AGENT] Ready. Open MATLAB"
FAIL_LINES = ("[AGENT] Pre-pass failed", "[AGENT] Full CNMFe run failed")
HOLD_LINES = ("[AGENT] Curator error", "Falling back to passthrough",
              "curator.py not yet available")
SETTLED = {"READY", "HOLD", "FAILED", "OUT", "REVIEWED"}

_log_fh = None


def emit(msg=""):
    """Print, and append to the log when one is open (not for --status)."""
    line = str(msg).encode("ascii", "replace").decode("ascii")
    print(line, flush=True)
    if _log_fh is not None:
        _log_fh.write(line + "\n")
        _log_fh.flush()


def now_s():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def task_dir():
    return DATA_PARENT / AREA / TASK


def _ts(line):
    try:
        return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def read_run(session_dir):
    """(time of the last 'Processing started', log lines from it on).  (None, [])
    when there is no log or no start line yet; the time alone is None when the
    start line carries no readable time."""
    log = Path(session_dir) / "agent_run.log"
    if not log.is_file():
        return None, []
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    starts = [i for i, l in enumerate(lines) if START_LINE in l]
    if not starts:
        return None, []
    return _ts(lines[starts[-1]]), lines[starts[-1]:]


def latest_start(tdir):
    """Newest 'Processing started' time over every session folder in the task
    folder: the watcher is serial, so a start after a session's own start means
    the watcher is done with that session."""
    best = None
    if not tdir.is_dir():
        return None
    for sd in tdir.iterdir():
        if sd.is_dir() and not sd.name.startswith("."):
            t, _ = read_run(sd)
            if t is not None and (best is None or t > best):
                best = t
    return best


def newest_log_mtime(tdir):
    best = None
    if not tdir.is_dir():
        return None
    for sd in tdir.iterdir():
        f = sd / "agent_run.log"
        if sd.is_dir() and f.is_file():
            m = f.stat().st_mtime
            best = m if best is None or m > best else best
    return best


def awaiting_count(session_dir):
    f = Path(session_dir) / "review_summary.txt"
    try:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Awaiting your review:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def state_of(session_dir, newest_start):
    """(STATE, reason) for one session folder.  Read-only."""
    sd = Path(session_dir)
    if not sd.is_dir():
        loose = sd.parent / (sd.name + ".tif")
        return "PENDING", ("tif waiting in the task folder" if loose.is_file()
                           else "no folder and no loose tif (look at it)")
    if (sd / "ROIs.jpg").exists():
        return "REVIEWED", "has ROIs.jpg (final review done)"
    a = read_assignment(sd)
    if a is not None:
        return "OUT", f"already out for review to {a.get('to', '-')} since {a.get('assigned', '?')}"
    start, run = read_run(sd)
    if not run:
        return "RUNNING", "no 'Processing started' line yet"
    hold = [l for l in run if any(h in l for h in HOLD_LINES)]
    if hold:
        return "HOLD", "curator error / passthrough set: " + hold[0][20:].strip()[:80]
    fail = [l for l in run if any(f in l for f in FAIL_LINES)]
    if fail:
        return "FAILED", fail[-1][20:].strip()[:80]
    if any(READY_LINE in l for l in run):
        missing = [n for n in ("ROIs_candidates.jpg", "review_neuron.mat", "review_report.pdf")
                   if not (sd / n).exists()]
        if missing:
            return "HOLD", "Ready logged but missing " + ", ".join(missing)
        return "READY", f"{awaiting_count(sd)} for review"
    if start is not None and newest_start is not None and newest_start > start:
        return "FAILED", "watcher moved on without logging Ready (see the watcher log)"
    return "RUNNING", (f"started {start:%m-%d %H:%M}" if start is not None
                       else "started (time unreadable)")


def poll(tdir, sessions):
    ns = latest_start(tdir)
    return [(name,) + state_of(tdir / name, ns) for name in sessions]


def counts(states):
    c = {}
    for _, s, _ in states:
        c[s] = c.get(s, 0) + 1
    order = ["READY", "RUNNING", "PENDING", "HOLD", "FAILED", "OUT", "REVIEWED"]
    return ", ".join(f"{k} {c[k]}" for k in order if k in c)


def table(states):
    for i, (name, s, why) in enumerate(states, 1):
        emit(f"  {i:2d} {s:<8} {name.replace('AVG5x-TSeries-', '')}  {why}")


def preflight(exchange, need_x):
    """Problems that stop a push (list of strings; empty = fine).  Read-only:
    nothing is created when something is missing."""
    probs = []
    if not exchange:
        probs.append("exchange root not set (CNMFE_EXCHANGE_ROOT / agent/.env)")
    else:
        ob = Path(exchange) / "outbox" / ASSIGNEE
        if not ob.is_dir():
            probs.append(f"{ob} not reachable or missing (operator: check the share; "
                         f"this script never creates it)")
    if need_x and not X_DRIVE.exists():
        probs.append("X: is not mapped in this console: the red-guide hook reads X:. "
                     "Run from a console where X: is mapped")
    if not Path(PYTHON_EXE).is_file():
        probs.append(f"python not found: {PYTHON_EXE}")
    return probs


def run_push(name, dry_run):
    """Run push_review_bundle.py for one session, streaming its output.  Returns
    the exit code."""
    rel = f"{AREA}\\{TASK}\\{name}"
    cmd = [PYTHON_EXE, str(PUSH_SCRIPT), rel, "--assignee", ASSIGNEE]
    if dry_run:
        cmd.append("--dry-run")
    p = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        emit("    " + line.rstrip())
    return p.wait()


def disable_quickedit():
    """Same idea as watcher._disable_quickedit: a stray click in this console
    must not freeze a script that waits for hours."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, (mode.value | 0x0080) & ~0x0040)
    except Exception:
        pass


def wait_until_settled(tdir, sessions, poll_secs, sleep=time.sleep, now=time.time):
    """Poll until every session is settled.  Returns the final states."""
    prev = {}
    warned_at = None
    while True:
        states = poll(tdir, sessions)
        changed = [(n, s, w) for n, s, w in states if prev.get(n) != s]
        if changed and prev:
            for n, s, w in changed:
                emit(f"  {s:<8} {n.replace('AVG5x-TSeries-', '')}  {w}")
        prev = {n: s for n, s, _ in states}
        if all(s in SETTLED for _, s, _ in states):
            return states
        emit(f"[{now_s()}] {counts(states)}; next check in {poll_secs} s")
        m = newest_log_mtime(tdir)
        idle_h = (now() - m) / 3600.0 if m is not None else None
        if (idle_h is not None and idle_h >= STALL_HOURS
                and (warned_at is None or now() - warned_at >= 3600)):
            warned_at = now()
            emit(f"  WARNING: no watcher log activity in {TASK} for {idle_h:.1f} h "
                 f"(watcher stopped, or frozen: press Esc in its window); still waiting")
        sleep(poll_secs)


def push_ready(tdir, states, dry_run, exchange, need_x, runner=run_push):
    """Push the READY sessions in order.  Returns (pushed, not_pushed, errors):
    lists of (name, why); errors = READY sessions that did not go.  A real push
    re-checks the outbox / X: before every session (a dry run does not need them)."""
    pushed, not_pushed, errors = [], [], []
    for name, s, why in states:
        if s != "READY":
            not_pushed.append((name, f"{s}: {why}"))
            continue
        probs = [] if dry_run else preflight(exchange, need_x)
        if probs:
            for pr in probs:
                emit(f"  STOP: {pr}")
            errors.append((name, "not pushed: " + "; ".join(probs)))
            continue
        s2, why2 = state_of(tdir / name, latest_start(tdir))
        if s2 != "READY":
            not_pushed.append((name, f"changed to {s2} before its push: {why2}"))
            continue
        emit(f"\n[{now_s()}] {'DRY RUN ' if dry_run else ''}push {name} -> {ASSIGNEE}")
        rc = runner(name, dry_run)
        if rc != 0:
            errors.append((name, f"push exited {rc} (see above)"))
            continue
        if not dry_run:
            a = read_assignment(tdir / name)
            if a is None or a.get("to") != ASSIGNEE:
                errors.append((name, "push exited 0 but no review_assigned.txt "
                                     f"to {ASSIGNEE} (look at it)"))
                continue
        pushed.append((name, why))
    return pushed, not_pushed, errors


def main(argv=None):
    global _log_fh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--status", action="store_true",
                    help="print the state of the 20 sessions and exit (read-only)")
    ap.add_argument("--dry-run", action="store_true",
                    help="run push_review_bundle.py --dry-run instead of the real push")
    ap.add_argument("--now", action="store_true",
                    help="do not wait: act on the sessions READY now")
    ap.add_argument("--poll", type=int, default=POLL_SECS, help="seconds between checks")
    ap.add_argument("--log", default=str(LOG_FILE), help="log file (appended)")
    args = ap.parse_args(argv)

    tdir = task_dir()
    need_x = bool(RETRO_GUIDE_BUILD and RETRO_RESULTS)
    if not tdir.is_dir():
        sys.exit(f"ERROR: task folder not found: {tdir}")

    if args.status:
        states = poll(tdir, SESSIONS)
        emit(f"[{now_s()}] {AREA}/{TASK}, first {len(SESSIONS)} of the 2026-11-29 batch "
             f"-> {ASSIGNEE}: {counts(states)}")
        table(states)
        probs = preflight(EXCHANGE_ROOT, need_x)
        emit("push preflight: " + ("ok" if not probs else "; ".join(probs)))
        return 0

    _log_fh = open(args.log, "a", encoding="ascii", errors="replace")
    disable_quickedit()
    emit("=" * 70)
    emit(f"[{now_s()}] start: {'DRY RUN, ' if args.dry_run else ''}"
         f"{'now' if args.now else 'wait until all settled'}; {len(SESSIONS)} sessions "
         f"in {tdir} -> outbox/{ASSIGNEE}")
    probs = preflight(EXCHANGE_ROOT, need_x)
    if probs:
        for pr in probs:
            emit(f"STOP: {pr}")
        if not args.dry_run:
            emit("Nothing pushed.")
            return 2
    states = poll(tdir, SESSIONS)
    table(states)
    if not args.now:
        try:
            states = wait_until_settled(tdir, SESSIONS, args.poll)
        except KeyboardInterrupt:
            emit(f"\n[{now_s()}] stopped by Ctrl-C while waiting. Nothing pushed.")
            return 1
        emit(f"\n[{now_s()}] all {len(SESSIONS)} settled: {counts(states)}")
        table(states)
    pushed, not_pushed, errors = push_ready(tdir, states, args.dry_run, EXCHANGE_ROOT, need_x)
    verb = "would push" if args.dry_run else "pushed"
    emit(f"\n[{now_s()}] done: {verb} {len(pushed)} of {len(SESSIONS)} to {ASSIGNEE}")
    for name, why in pushed:
        emit(f"  {verb:<10} {name.replace('AVG5x-TSeries-', '')}  ({why})")
    for name, why in errors:
        emit(f"  PUSH ERROR {name.replace('AVG5x-TSeries-', '')}  {why}")
    for name, why in not_pushed:
        emit(f"  NOT pushed {name.replace('AVG5x-TSeries-', '')}  {why}")
    return 3 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
