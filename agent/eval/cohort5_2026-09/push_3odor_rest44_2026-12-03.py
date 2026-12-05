"""
push_3odor_rest44_2026-12-03.py -- push the last 44 sessions of the 2026-11-29
3odor batch, each to the reviewer who owns its field of view.

OPERATOR-RUN.  A real run writes to the lab server, through
agent/push_review_bundle.py and nothing else: copy-only into
outbox/<reviewer>/vCA1/3odor/<session>/, the session tif once into
X:\\Jeremy\\for CNMFe, and the retro red-guide hook for these pnb* sessions.
This script itself only READS the server (is outbox/<reviewer> there).  Claude
runs it only with --status or --dry-run.

Who gets what (user 2026-12-03: by what each reviewer already reviewed, in
whole fields of view; dealt by Claude, frozen below):
  held    a session of the same 3odor field is already out to, or was reviewed
          by, that reviewer (the 20 pushed 2026-11-30 and the 3 dim-run
          sessions, all Taylor).  Checked again from the markers at run time.
  6odor   nobody holds the field in 3odor; it is the same field as a
          6odorDualDiffRew session that reviewer reviewed (reviewer of record;
          registration of 2026-11-11, agent/eval/3odor_intake_2026-11/fov,
          same-field cut 0.354).
  animal  nobody holds the field and it matches no 6odor field; it goes to the
          reviewer of the animal's 6odor sessions.
  user    the user, 2026-12-03: "route Yawen's six to Taylor".  pnb104-C and
          pnb105-C are fields Yawen reviewed in 6odor; she has no outbox
          folder on the server.
Fields are the imaging sheet's letters (Notes), checked against the
registration.  One group follows the images, not the letter: pnb104 10/1
("new FOVC"), 10/2 and 10/9 ("FOVA") are one field (0.78-0.91) and not the
9/23-9/29 FOVA that Taylor holds (0.20 at most); it is named pnb104-C here.

  python push_3odor_rest44_2026-12-03.py --status       (read-only table, exits)
  python push_3odor_rest44_2026-12-03.py --dry-run      (push --dry-run for each)
  python push_3odor_rest44_2026-12-03.py                (operator: push)
  add --only <reviewer> for one reviewer's share

A session is pushed only when it is READY (curated, complete review set, no
marker, no ROIs.jpg: the first-20 script's test), its field is still held as
recorded, and outbox/<reviewer> exists on the server.  A missing reviewer
folder is never created from here (the operator creates it).  A session that
is not pushed is listed with the reason.  Run it in a console where X: is
mapped (the red-guide hook reads X:), with the valence python by full path.
Ctrl-C stops it; a second run goes on where it stopped (pushed sessions show
as OUT).  A log is appended to push_3odor_rest44_2026-12-03.log next to this
file (not with --status).  Nothing in this file deletes or moves anything.
"""
import argparse
import importlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(HERE))
from local_config import (DATA_PARENT, EXCHANGE_ROOT, PYTHON_EXE,   # noqa: E402
                          REPO_ROOT, RETRO_GUIDE_BUILD, RETRO_RESULTS)
from review_prep import read_assignment                              # noqa: E402

F20 = importlib.import_module("push_3odor_first20_2026-11-29")       # state_of, latest_start

AREA = "vCA1"
TASK = "3odor"
PREFIX = "AVG5x-TSeries-"
PUSH_SCRIPT = AGENT / "push_review_bundle.py"
LOG_FILE = Path(__file__).with_suffix(".log")
X_DRIVE = Path("X:/")

# field: (reviewer, basis, evidence, sessions of this field already out or reviewed)
FIELDS = {
    "pnb99-A": ("Taylor", "held", "", ["092326-pnb99-398um-3z-000", "092426-pnb99-396um-3z-000",
                                       "092926-pnb99-518um-3z-000"]),
    "pnb99-C": ("Taylor", "held", "", ["100126-pnb99-493um-3z-000"]),
    "pnb99-D": ("Taylor", "animal", "best 6odor score 0.20; pnb99 6odor all Taylor", []),
    "pnb102-A": ("Taylor", "held", "", ["092326-pnb102-475um-3z-001", "092426-pnb102-470um-3z-000",
                                        "092926-pnb102-460um-3z-000"]),
    "pnb102-B": ("Taylor", "held", "", ["093026-pnb102-600um-3z-000"]),
    "pnb102-C": ("Taylor", "held", "", ["100126-pnb102-680um-3z-000"]),
    "pnb104-B": ("Taylor", "held", "", ["093026-pnb104-521um-3z-000"]),
    "pnb104-C": ("Taylor", "user", "6odor field 090826-pnb104-425um (Yawen) 0.61 / 0.61 / 0.38", []),
    "pnb105-A": ("Taylor", "held", "", ["092326-pnb105-420um-35z-000", "092426-pnb105-404um-35z-001"]),
    "pnb105-B": ("Taylor", "held", "", ["093026-pnb105-340um-35z-000"]),
    "pnb105-C": ("Taylor", "user", "6odor field 090626-pnb105-472um (Yawen) 0.43 for 10/1", []),
    "pnb106-A": ("Taylor", "held", "", ["092326-pnb106-230um-4z-000", "092426-pnb106-207um-4z-000",
                                        "092926-pnb106-257um-4z-000"]),
    "pnb106-B": ("Taylor", "held", "", ["093026-pnb106-288um-4z-000"]),
    "pnb106-C": ("Alisia", "6odor", "090526-pnb106-180um (Alisia) 0.78 / 0.40", []),
    "pnb109-A": ("Taylor", "held", "", ["092326-pnb109-360um-25z-000", "092426-pnb109-351um-25z-000"]),
    "pnb109-B": ("Taylor", "animal", "best 6odor score 0.26; pnb109 6odor all Taylor", []),
    "pnb109-C": ("Taylor", "6odor", "090526-pnb109-505um (Taylor) 0.73 for 10/3", []),
}

# session (without the AVG5x-TSeries- prefix) and its field, in name order
PLAN = """
100126-pnb104-435um-3z-000    pnb104-C
100126-pnb105-470um-35z-000   pnb105-C
100126-pnb106-195um-4z-000    pnb106-C
100126-pnb109-440um-25z-000   pnb109-A
100226-pnb102-618um-3z-000    pnb102-B
100226-pnb104-433um-3z-000    pnb104-C
100226-pnb105-373um-35z-000   pnb105-A
100226-pnb106-221um-4z-000    pnb106-C
100226-pnb109-310um-25z-000   pnb109-B
100226-pnb99-392um-3z-000     pnb99-A
100326-pnb105-363um-35z-000   pnb105-A
100326-pnb109-515um-25z-000   pnb109-C
100426-pnb109-424um-25z-000   pnb109-A
100826-pnb102-690um-3z-000    pnb102-C
100826-pnb104-524um-3z-000    pnb104-B
100826-pnb105-460um-35z-000   pnb105-C
100826-pnb109-320um-25z-000   pnb109-B
100826-pnb99-492um-3z-000     pnb99-C
100926-pnb102-452um-3z-000    pnb102-A
100926-pnb104-415um-3z-000    pnb104-C
100926-pnb105-375um-35z-000   pnb105-A
100926-pnb99-392um-3z-000     pnb99-A
101226-pnb106-212um-4z-000    pnb106-C
101226-pnb109-427um-25z-000   pnb109-A
101326-pnb102-632um-3z-000    pnb102-B
101326-pnb105-336um-35z-000   pnb105-B
101326-pnb106-263um-4z-000    pnb106-A
101326-pnb109-500um-25z-000   pnb109-C
101326-pnb99-560um-3z-000     pnb99-D
101426-pnb102-688um-3z-000    pnb102-C
101426-pnb105-443um-35z-000   pnb105-C
101426-pnb106-265um-4z-001    pnb106-B
101426-pnb109-267um-25z-000   pnb109-B
101426-pnb99-574um-3z-000     pnb99-D
101526-pnb102-466um-3z-000    pnb102-A
101526-pnb105-374um-35z-000   pnb105-A
101526-pnb106-213um-4z-000    pnb106-C
101526-pnb109-400um-25z-000   pnb109-A
101526-pnb99-473um-3z-000     pnb99-C
101626-pnb102-644um-3z-000    pnb102-B
101626-pnb105-312um-35z-000   pnb105-B
101626-pnb106-255um-4z-000    pnb106-A
101626-pnb109-487um-25z-000   pnb109-C
101626-pnb99-366um-3z-000     pnb99-A
"""
ASSIGN = [(PREFIX + ln.split()[0], ln.split()[1]) for ln in PLAN.strip().splitlines()]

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


def short(name):
    return name.replace(PREFIX, "")


def reviewers():
    return sorted({FIELDS[f][0] for _, f in ASSIGN})


def holder_problem(tdir, field):
    """Why the field is no longer held as recorded, or None.  Read-only: looks
    at the review_assigned.txt of the field's sessions that are already out."""
    who, _, _, holders = FIELDS[field]
    for h in holders:
        to = (read_assignment(Path(tdir) / (PREFIX + h)) or {}).get("to")
        if to != who:
            return f"{h} of this field is marked to {to or 'nobody'}, not {who}"
    return None


def state_now(tdir, name, field):
    """(STATE, reason): the first-20 script's state, and FIELD when the session
    is READY but its field is no longer held as recorded."""
    state, why = F20.state_of(Path(tdir) / name, F20.latest_start(Path(tdir)))
    if state == "READY":
        hp = holder_problem(tdir, field)
        if hp:
            return "FIELD", hp
    return state, why


def poll(tdir, only=None):
    """[(name, field, reviewer, STATE, reason)] in plan order.  Read-only."""
    rows = []
    for name, field in ASSIGN:
        who = FIELDS[field][0]
        if only and who.lower() != only.lower():
            continue
        rows.append((name, field, who) + state_now(tdir, name, field))
    return rows


def n_review(why):
    try:
        return int(str(why).split()[0])
    except (ValueError, IndexError):
        return None


def table(rows):
    for i, (name, field, who, state, why) in enumerate(rows, 1):
        emit(f"  {i:2d} {state:<8} {who:<7} {field:<9} {FIELDS[field][1]:<6} {short(name):<28} {why}")


def totals(rows):
    for who in reviewers():
        mine = [r for r in rows if r[2] == who]
        if not mine:
            continue
        ready = [r for r in mine if r[3] == "READY"]
        ns = [n_review(r[4]) for r in ready]
        cand = (f"{sum(ns)} for review" if ns and None not in ns else "review count unreadable")
        fields = sorted({r[1] for r in mine})
        emit(f"  {who}: {len(mine)} session(s), {len(ready)} READY ({cand}); "
             f"fields {', '.join(fields)}")


def preflight(exchange, need_x, who):
    """Problems that stop a push to this reviewer (list of strings; empty =
    fine).  Read-only: nothing is created when something is missing."""
    probs = []
    if not exchange:
        probs.append("exchange root not set (CNMFE_EXCHANGE_ROOT / agent/.env)")
    else:
        ob = Path(exchange) / "outbox" / who
        if not ob.is_dir():
            probs.append(f"{ob} does not exist or is not reachable (the operator creates a "
                         f"reviewer's outbox folder; this script never does)")
    if need_x and not X_DRIVE.exists():
        probs.append("X: is not mapped in this console: the red-guide hook reads X:. "
                     "Run from a console where X: is mapped")
    if not Path(PYTHON_EXE).is_file():
        probs.append(f"python not found: {PYTHON_EXE}")
    return probs


def run_push(name, who, dry_run):
    """Run push_review_bundle.py for one session, streaming its output.  Returns
    the exit code."""
    rel = f"{AREA}\\{TASK}\\{name}"
    cmd = [PYTHON_EXE, str(PUSH_SCRIPT), rel, "--assignee", who]
    if dry_run:
        cmd.append("--dry-run")
    p = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for line in p.stdout:
        emit("    " + line.rstrip())
    return p.wait()


def push_rows(tdir, rows, dry_run, exchange, need_x, runner=run_push):
    """Push the READY sessions in order.  Returns (pushed, not_pushed, errors),
    lists of (name, reviewer, why); errors = READY sessions that did not go.  A
    real push checks the reviewer's outbox and X: before every session; a dry
    run only notes what a real push would stop on."""
    pushed, not_pushed, errors = [], [], []
    for name, field, who, state, why in rows:
        if state != "READY":
            not_pushed.append((name, who, f"{state}: {why}"))
            continue
        probs = preflight(exchange, need_x, who)
        if probs and not dry_run:
            for pr in probs:
                emit(f"  STOP ({short(name)} -> {who}): {pr}")
            errors.append((name, who, "not pushed: " + "; ".join(probs)))
            continue
        s2, why2 = state_now(tdir, name, field)
        if s2 != "READY":
            not_pushed.append((name, who, f"changed to {s2} before its push: {why2}"))
            continue
        emit(f"\n[{now_s()}] {'DRY RUN ' if dry_run else ''}push {name} -> {who}  "
             f"({field}, {FIELDS[field][1]})")
        for pr in probs:
            emit(f"    NOTE: a real push would stop here: {pr}")
        rc = runner(name, who, dry_run)
        if rc != 0:
            errors.append((name, who, f"push exited {rc} (see above)"))
            continue
        if not dry_run:
            a = read_assignment(Path(tdir) / name)
            if a is None or a.get("to") != who:
                errors.append((name, who, "push exited 0 but no review_assigned.txt "
                                          f"to {who} (look at it)"))
                continue
        pushed.append((name, who, why))
    return pushed, not_pushed, errors


def main(argv=None):
    global _log_fh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--status", action="store_true",
                    help="print the plan and the state of each session, then exit (read-only)")
    ap.add_argument("--dry-run", action="store_true",
                    help="run push_review_bundle.py --dry-run instead of the real push")
    ap.add_argument("--only", help="only this reviewer's share")
    ap.add_argument("--log", default=str(LOG_FILE), help="log file (appended)")
    args = ap.parse_args(argv)

    tdir = DATA_PARENT / AREA / TASK
    need_x = bool(RETRO_GUIDE_BUILD and RETRO_RESULTS)
    if not tdir.is_dir():
        sys.exit(f"ERROR: task folder not found: {tdir}")
    whos = reviewers()
    if args.only:
        match = [w for w in whos if w.lower() == args.only.lower()]
        if not match:
            sys.exit(f"ERROR: --only {args.only}: not one of {', '.join(whos)}")
        whos = match

    if args.status:
        rows = poll(tdir, args.only)
        emit(f"[{now_s()}] {AREA}/{TASK}, last {len(ASSIGN)} of the 2026-11-29 batch"
             f"{' (only ' + whos[0] + ')' if args.only else ''}:")
        table(rows)
        totals(rows)
        for who in whos:
            probs = preflight(EXCHANGE_ROOT, need_x, who)
            emit(f"push preflight {who}: " + ("ok" if not probs else "; ".join(probs)))
        return 0

    _log_fh = open(args.log, "a", encoding="ascii", errors="replace")
    emit("=" * 70)
    rows = poll(tdir, args.only)
    emit(f"[{now_s()}] start: {'DRY RUN, ' if args.dry_run else ''}{len(rows)} sessions in "
         f"{tdir} -> outbox/<reviewer> ({', '.join(whos)})")
    table(rows)
    totals(rows)
    try:
        pushed, not_pushed, errors = push_rows(tdir, rows, args.dry_run, EXCHANGE_ROOT, need_x)
    except KeyboardInterrupt:
        emit(f"\n[{now_s()}] stopped by Ctrl-C. Sessions already pushed are above; run again "
             f"to go on (they show as OUT; an interrupted copy is replaced).")
        return 1
    verb = "would push" if args.dry_run else "pushed"
    emit(f"\n[{now_s()}] done: {verb} {len(pushed)} of {len(rows)}")
    for who in whos:
        n = sum(1 for _, w, _ in pushed if w == who)
        emit(f"  {who}: {verb} {n}")
    for name, who, why in pushed:
        emit(f"  {verb:<10} {who:<7} {short(name)}  ({why})")
    for name, who, why in errors:
        emit(f"  PUSH ERROR {who:<7} {short(name)}  {why}")
    for name, who, why in not_pushed:
        emit(f"  NOT pushed {who:<7} {short(name)}  {why}")
    return 3 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
