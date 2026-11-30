"""
test_push_3odor_first20_2026-11-29.py -- temp-directory test for
push_3odor_first20_2026-11-29.py.

Every root the push touches is pointed at a fresh temp tree BEFORE anything
from agent/ is imported (real environment variables win over agent/.env):
CNMFE_DATA_PARENT, CNMFE_EXCHANGE_ROOT, CNMFE_FORCNMFE_ROOT (an empty temp
folder, so the tif copy finds no mapped folder), CNMFE_RETRO_RESULTS (missing,
so no guide lookup) and CNMFE_RETRO_GUIDE_BUILD=0 (no hook).  The test refuses
to run unless every one of them resolves inside the temp tree.  The last part
runs the REAL push_review_bundle.py, non-dry, into the temp exchange.

  python test_push_3odor_first20_2026-11-29.py
"""
import os
import sys
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="push20_test_"))
os.environ["CNMFE_DATA_PARENT"] = str(TMP / "data")
os.environ["CNMFE_EXCHANGE_ROOT"] = str(TMP / "exchange")
os.environ["CNMFE_FORCNMFE_ROOT"] = str(TMP / "forcnmfe")
os.environ["CNMFE_RETRO_RESULTS"] = str(TMP / "retro_missing")
os.environ["CNMFE_RETRO_GUIDE_BUILD"] = "0"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import local_config  # noqa: E402

for name in ("DATA_PARENT", "EXCHANGE_ROOT", "FORCNMFE_ROOT", "RETRO_RESULTS"):
    v = str(getattr(local_config, name))
    if not Path(v).resolve().is_relative_to(TMP.resolve()):
        sys.exit(f"ABORT: {name} = {v} is outside the temp tree")
assert local_config.RETRO_GUIDE_BUILD is False

import importlib  # noqa: E402
P = importlib.import_module("push_3odor_first20_2026-11-29")

FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


TD = TMP / "data" / "vCA1" / "3odor"
TD.mkdir(parents=True)
(TMP / "exchange" / "outbox" / "Taylor").mkdir(parents=True)
(TMP / "forcnmfe").mkdir()


def log_lines(*pairs):
    return "\n".join(f"{t}  {m}" for t, m in pairs) + "\n"


def make_ready(name, start="2026-11-29 20:20:47", n=12, extra=(), td=None):
    sd = (td or TD) / name
    sd.mkdir(parents=True, exist_ok=True)
    for f in ("review_neuron.mat", "ROIs_candidates.jpg", "review_report.pdf",
              "Cn.mat", "pnr.mat", "Ybg_weights.mat", name + ".mat", name + ".tif"):
        (sd / f).write_bytes(os.urandom(2048))
    (sd / "review_summary.txt").write_text(f"Awaiting your review:   {n} neurons\n")
    lines = [(start, "[AGENT] Processing started"), (start, "  [PARAMS] Final parameters: x")]
    lines += list(extra)
    lines += [(start, "[AGENT] Ready. Open MATLAB and run: run_final_review.m")]
    (sd / "agent_run.log").write_text(log_lines(*lines))
    return sd


def make_running(name, start, td=None):
    sd = (td or TD) / name
    sd.mkdir(parents=True, exist_ok=True)
    (sd / (name + ".tif")).write_bytes(b"x")
    (sd / "agent_run.log").write_text(log_lines((start, "[AGENT] Processing started")))
    return sd


S = P.SESSIONS
print(f"temp tree: {TMP}")

print("\n1. states")
check(len(S) == 20 and S == sorted(S, key=str.lower), "20 sessions, in the watcher's (name) order")
(TD / (S[0] + ".tif")).write_bytes(b"x")
check(P.state_of(TD / S[0], None)[0] == "PENDING", "loose tif -> PENDING")
make_ready(S[0], "2026-11-29 20:20:47")
check(P.state_of(TD / S[0], None) == ("READY", "12 neurons for review"), "Ready + full set -> READY (count read)")
(TD / (S[0] + ".tif")).unlink()       # test scratch only: the loose tif became the folder
make_running(S[1], "2026-11-29 20:51:38")
ns = P.latest_start(TD)
check(P.state_of(TD / S[1], ns)[0] == "RUNNING", "started, latest start -> RUNNING")
make_running(S[2], "2026-11-29 21:20:07")
ns = P.latest_start(TD)
st = P.state_of(TD / S[1], ns)
check(st[0] == "FAILED" and "moved on" in st[1], "later session started, no Ready -> FAILED (moved on)")
sd = make_running(S[3], "2026-11-29 21:49:08")
with open(sd / "agent_run.log", "a") as f:
    f.write("2026-11-29 21:59:00  [AGENT] Full CNMFe run failed. Check agent_run.log.\n")
check(P.state_of(TD / S[3], None)[0] == "FAILED", "'Full CNMFe run failed' -> FAILED")
make_ready(S[4], "2026-11-29 22:17:58",
           extra=[("2026-11-29 22:40:00", "[AGENT] Curator error: boom"),
                  ("2026-11-29 22:40:00", "[AGENT] Falling back to passthrough review (all candidates).")])
check(P.state_of(TD / S[4], None)[0] == "HOLD", "curator error / passthrough -> HOLD")
sd = make_ready(S[5])
(sd / "review_report.pdf").unlink()   # test scratch only
st = P.state_of(TD / S[5], None)
check(st[0] == "HOLD" and "review_report.pdf" in st[1], "Ready but no PDF -> HOLD")
sd = make_ready(S[6])
(sd / "review_assigned.txt").write_text("assigned: 2026-11-21 20:56\nto: Taylor\nby: x\n")
check(P.state_of(TD / S[6], None)[0] == "OUT", "review_assigned.txt -> OUT")
sd = make_ready(S[7])
(sd / "ROIs.jpg").write_bytes(b"x")
check(P.state_of(TD / S[7], None)[0] == "REVIEWED", "ROIs.jpg -> REVIEWED")
# a re-run after a failure: the last start counts
sd = make_running(S[8], "2026-11-29 22:00:00")
with open(sd / "agent_run.log", "a") as f:
    f.write("2026-11-29 22:01:00  [AGENT] Pre-pass failed. Check agent_run.log.\n"
            "2026-11-30 09:00:00  [AGENT] Processing started\n")
check(P.state_of(TD / S[8], P.latest_start(TD))[0] == "RUNNING",
      "failure before the LAST start is ignored (re-run) -> RUNNING")

print("\n2. --status writes nothing")
before = sorted(str(p) for p in TMP.rglob("*"))
rc = P.main(["--status", "--log", str(TMP / "status.log")])
after = sorted(str(p) for p in TMP.rglob("*"))
check(rc == 0 and before == after, "--status: exit 0, temp tree unchanged, no log file")

print("\n3. wait loop: waits while anything is unsettled, then pushes READY only, in order")
# reset to a clean scenario: 20 sessions, all pending except the first two
TD2 = TMP / "data2" / "vCA1" / "3odor"
TD2.mkdir(parents=True)
for nm in S:
    (TD2 / (nm + ".tif")).write_bytes(b"x")
step = {"i": 0}
from datetime import datetime, timedelta  # noqa: E402
T0 = datetime(2026, 11, 29, 20, 20, 47)


def fake_sleep(_secs):
    # each "poll interval" the watcher finishes one session and starts the next
    i = step["i"]
    if i > 40:
        raise RuntimeError("wait loop did not settle within 40 polls")
    if i < len(S):
        (TD2 / (S[i] + ".tif")).replace(TD2 / (S[i] + ".tif.done"))
        t = (T0 + timedelta(minutes=30 * i)).strftime("%Y-%m-%d %H:%M:%S")
        if i == 3:
            make_running(S[i], t, td=TD2)
            with open(TD2 / S[i] / "agent_run.log", "a") as f:
                f.write(f"{t}  [AGENT] Full CNMFe run failed. Check agent_run.log.\n")
        else:
            make_ready(S[i], t, td=TD2)
    step["i"] += 1


polls = []
orig_poll = P.poll


def counting_poll(tdir, sessions):
    polls.append(1)
    return orig_poll(tdir, sessions)


P.poll = counting_poll
P._log_fh = open(TMP / "wait.log", "w")
states = P.wait_until_settled(TD2, S, 1, sleep=fake_sleep)
P._log_fh.close()
P._log_fh = None
P.poll = orig_poll
check(all(s in P.SESSIONS and st in P.SETTLED for s, st, _ in states), "returns only when all settled")
check(len(polls) == 21, f"polled 21 times (20 sleeps + final), got {len(polls)}")
calls = []
pushed, not_pushed, errors = P.push_ready(
    TD2, states, False, str(TMP / "exchange"), False,
    runner=lambda n, d: (calls.append(n), (TD2 / n / "review_assigned.txt").write_text(
        "assigned: x\nto: Taylor\nby: stub\n"), 0)[2])
check(calls == [s for s in S if s != S[3]], "19 pushed, in order, the failed one skipped")
check(len(pushed) == 19 and not errors and len(not_pushed) == 1
      and not_pushed[0][0] == S[3] and "FAILED" in not_pushed[0][1], "summary: 19 pushed, 1 FAILED listed")

print("\n4. a missing outbox stops a real push; nothing is created")
for nm in S:
    a = TD2 / nm / "review_assigned.txt"
    if a.exists():
        a.unlink()                          # test scratch only
states = P.poll(TD2, S)
calls.clear()
gone = TMP / "exchange_missing"
pushed, not_pushed, errors = P.push_ready(TD2, states, False, str(gone), False,
                                          runner=lambda n, d: (calls.append(n), 0)[1])
check(not calls and not pushed and len(errors) == 19, "no push call; 19 listed as errors")
check(not gone.exists(), "missing exchange root was not created")
pushed, not_pushed, errors = P.push_ready(TD2, states, True, str(gone), False,
                                          runner=lambda n, d: (calls.append((n, d)), 0)[1])
check(len(calls) == 19 and all(d for _, d in calls), "dry run does not need the outbox (19 dry calls)")
P.X_DRIVE = TMP / "no_X_drive"
pf = P.preflight(str(TMP / "exchange"), True)
check(len(pf) == 1 and "X: is not mapped" in pf[0], "preflight: X: missing is reported when the hook needs it")
check(P.preflight(str(TMP / "exchange"), False) == [], "preflight: ok when the hook is off")

print("\n5. end to end: REAL push_review_bundle.py into the temp exchange")
# first tree: S[0] READY, S[4] HOLD, S[6] OUT, S[7] REVIEWED, others vary
rc = P.main(["--now", "--log", str(TMP / "e2e.log")])
P._log_fh.close()
P._log_fh = None
dest = TMP / "exchange" / "outbox" / "Taylor" / "vCA1" / "3odor" / S[0]
check(rc == 0, f"exit 0 (got {rc})")
got = sorted(p.name for p in dest.iterdir()) if dest.is_dir() else []
want = sorted([S[0] + ".mat", "review_neuron.mat", "Cn.mat", "pnr.mat", "Ybg_weights.mat",
               "review_report.pdf", "review_summary.txt", "run_final_review.m"])
check(got == want, f"bundle in temp outbox has the 8 expected files ({len(got)})")
check(all((dest / f).read_bytes() == (TD / S[0] / f).read_bytes()
          for f in want if f != "run_final_review.m"), "bundle files are byte-identical copies")
a = P.read_assignment(TD / S[0])
check(a is not None and a.get("to") == "Taylor", "local marker written: to Taylor")
others = [p.name for p in (TMP / "exchange" / "outbox" / "Taylor" / "vCA1" / "3odor").iterdir()]
check(others == [S[0]], "only the READY session went out (HOLD/OUT/REVIEWED/FAILED did not)")
check(list((TMP / "forcnmfe").iterdir()) == [], "for-CNMFe: unmapped folder not created, no tif copied")
e2e = (TMP / "e2e.log").read_text()
check("NOT copied" in e2e or "not reachable" in e2e, "push reported the tif was not copied")
check(not (TD / S[0] / "red_guide.png").exists(), "no red guide (retro root missing)")
check(all(ord(c) < 128 for c in e2e), "log is ASCII")
rc2 = P.main(["--now", "--log", str(TMP / "e2e2.log")])
P._log_fh.close()
P._log_fh = None
check(rc2 == 0 and "OUT" in (TMP / "e2e2.log").read_text(), "second run: session is OUT, not re-pushed")

print(f"\ntemp tree left for inspection: {TMP}")
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
