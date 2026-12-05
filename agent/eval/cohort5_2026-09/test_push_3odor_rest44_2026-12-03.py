"""
test_push_3odor_rest44_2026-12-03.py -- temp-directory test for
push_3odor_rest44_2026-12-03.py.

Every root the push touches is pointed at a fresh temp tree BEFORE anything
from agent/ is imported (real environment variables win over agent/.env):
CNMFE_DATA_PARENT, CNMFE_EXCHANGE_ROOT, CNMFE_FORCNMFE_ROOT (an empty temp
folder, so the tif copy finds no mapped folder), CNMFE_RETRO_RESULTS (missing,
so no guide lookup) and CNMFE_RETRO_GUIDE_BUILD=0 (no hook).  The test refuses
to run unless every one of them resolves inside the temp tree.  Parts 5 and 6
run the REAL push_review_bundle.py, dry and non-dry, into the temp exchange.

  python test_push_3odor_rest44_2026-12-03.py
"""
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="push44_test_"))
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
P = importlib.import_module("push_3odor_rest44_2026-12-03")
F20 = P.F20

FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def close_log():
    if P._log_fh is not None:
        P._log_fh.close()
        P._log_fh = None


TD = TMP / "data" / "vCA1" / "3odor"
TD.mkdir(parents=True)
EX = TMP / "exchange"
(EX / "outbox" / "Taylor").mkdir(parents=True)
# no outbox/Alisia in the temp exchange: a reviewer folder that is missing must stop that reviewer
(TMP / "forcnmfe").mkdir()
PRE = P.PREFIX
NAMES = [n for n, _ in P.ASSIGN]
WHO = {n: P.FIELDS[f][0] for n, f in P.ASSIGN}
DIMRUN = ["092926-pnb102-460um-3z-000", "092926-pnb99-518um-3z-000", "100126-pnb99-493um-3z-000"]


def make_ready(name, n=12, extra=()):
    sd = TD / name
    sd.mkdir(parents=True, exist_ok=True)
    for f in ("review_neuron.mat", "ROIs_candidates.jpg", "review_report.pdf",
              "Cn.mat", "pnr.mat", "Ybg_weights.mat", name + ".mat", name + ".tif"):
        (sd / f).write_bytes(os.urandom(2048))
    (sd / "review_summary.txt").write_text(f"Awaiting your review:   {n} neurons\n")
    t = "2026-11-30 20:00:00"
    lines = [(t, "[AGENT] Processing started")] + list(extra)
    lines += [(t, "[AGENT] Ready. Open MATLAB and run: run_final_review.m")]
    (sd / "agent_run.log").write_text("\n".join(f"{a}  {b}" for a, b in lines) + "\n")
    return sd


def mark(short_name, to):
    sd = TD / (PRE + short_name)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "review_assigned.txt").write_text(f"assigned: 2026-11-30 16:05\nto: {to}\nby: test\n")


def tree(root):
    return sorted(str(p) for p in Path(root).rglob("*"))


print(f"temp tree: {TMP}")

print("\n1. the plan")
check(len(NAMES) == 44 and len(set(NAMES)) == 44, "44 sessions, no repeat")
check(NAMES == sorted(NAMES, key=str.lower), "in name order")
conf = [ln.strip() for ln in (HERE.parents[0] / "global_model_2026-11" / "results" / "confirm_3odor"
                              / "sessions.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
check(len(conf) == 64 and set(NAMES) == set(conf) - set(F20.SESSIONS),
      "the 44 = the 64 sessions of the 2026-11-29 batch minus the 20 pushed 2026-11-30")
check({f for _, f in P.ASSIGN} == set(P.FIELDS), "every field in the plan is defined, and every defined field is used")
check(all(n.split("-")[3] == f.split("-")[0] for n, f in P.ASSIGN), "each session's animal is its field's animal")
cnt = Counter(WHO.values())
check(dict(cnt) == {"Taylor": 40, "Alisia": 4}, f"Taylor 40, Alisia 4 (got {dict(cnt)})")
per_field = Counter(f for _, f in P.ASSIGN)
check(per_field["pnb104-C"] == 3 and per_field["pnb105-C"] == 3 and per_field["pnb106-C"] == 4
      and P.FIELDS["pnb104-C"][:2] == ("Taylor", "user") and P.FIELDS["pnb105-C"][:2] == ("Taylor", "user")
      and P.FIELDS["pnb106-C"][:2] == ("Alisia", "6odor"),
      "pnb104-C (3) and pnb105-C (3) routed to Taylor by the user; pnb106-C (4) to Alisia")
holders = [h for f in P.FIELDS.values() for h in f[3]]
out_already = {s.replace(PRE, "") for s in F20.SESSIONS} | set(DIMRUN)
check(len(holders) == len(set(holders)) == 19 and set(holders) <= out_already,
      "19 holder sessions, all among the 20 pushed + the 3 dim-run sessions")
check(not (set(PRE + h for h in holders) & set(NAMES)), "no holder is itself in the plan")
check(all((b == "held") == bool(h) for _, b, _, h in P.FIELDS.values()),
      "a field is 'held' exactly when it lists a session already out")
check(all(w == "Taylor" for w, b, _, _ in P.FIELDS.values() if b == "held"), "every held field is Taylor's")
check(all(h.split("-")[1] == k.split("-")[0] for k, f in P.FIELDS.items() for h in f[3]),
      "each holder belongs to its field's animal")

print("\n2. states and the field check")
for i, nm in enumerate(NAMES):
    make_ready(nm, n=10 + i)
for h in holders:
    mark(h, "Taylor")
rows = P.poll(TD)
check(len(rows) == 44 and all(r[3] == "READY" for r in rows), "44 READY when every holder is marked to Taylor")
check(rows[0][4] == "10 neurons for review" and P.n_review(rows[0][4]) == 10
      and P.n_review("? for review") is None, "review count read from review_summary.txt")
mark("092326-pnb106-230um-4z-000", "Aneesh")
rows = P.poll(TD)
bad = [short for short in (P.short(r[0]) for r in rows if r[3] == "FIELD")]
check(bad == ["101326-pnb106-263um-4z-000", "101626-pnb106-255um-4z-000"],
      f"a holder re-dealt to someone else blocks exactly its field's sessions ({bad})")
check("marked to Aneesh, not Taylor" in [r for r in rows if r[3] == "FIELD"][0][4], "and says why")
(TD / (PRE + "092326-pnb106-230um-4z-000") / "review_assigned.txt").write_text("assigned: x\nby: test\n")
check([r[3] for r in P.poll(TD)].count("FIELD") == 2, "a holder marker with no reviewer blocks it too")
mark("092326-pnb106-230um-4z-000", "Taylor")
check(len(P.poll(TD, "taylor")) == 40 and len(P.poll(TD, "Alisia")) == 4, "--only filters by reviewer")

print("\n3. --status writes nothing")
before = tree(TMP)
rc = P.main(["--status", "--log", str(TMP / "status.log")])
check(rc == 0 and before == tree(TMP), "--status: exit 0, temp tree unchanged, no log file")

print("\n4. guards (stub runner)")
rows = P.poll(TD)
calls = []
gone = TMP / "exchange_missing"
pushed, not_pushed, errors = P.push_rows(TD, rows, False, str(gone), False,
                                         runner=lambda n, w, d: (calls.append(n), 0)[1])
check(not calls and not pushed and len(errors) == 44, "missing exchange: no push call, 44 listed as errors")
check(not gone.exists(), "missing exchange root was not created")
pushed, not_pushed, errors = P.push_rows(TD, rows, True, str(gone), False,
                                         runner=lambda n, w, d: (calls.append((n, w, d)), 0)[1])
check(len(calls) == 44 and all(d for _, _, d in calls) and all(WHO[n] == w for n, w, _ in calls),
      "dry run: 44 dry calls, each with its own reviewer")
calls.clear()
pushed, not_pushed, errors = P.push_rows(TD, rows, False, str(EX), False,
                                         runner=lambda n, w, d: (calls.append((n, w)), 0)[1])
check(len(calls) == 40 and all(w != "Alisia" for _, w in calls),
      "real push without outbox/Alisia: 40 calls, none for Alisia")
check(len(errors) == 44 and sum("does not exist" in e[2] for e in errors) == 4,
      "the 4 Alisia sessions are errors (folder missing); the 40 stub calls wrote no marker, so errors too")
check(not (EX / "outbox" / "Alisia").exists(), "outbox/Alisia was not created")
real_x = P.X_DRIVE
P.X_DRIVE = TMP / "no_X_drive"
pf = P.preflight(str(EX), True, "Taylor")
check(len(pf) == 1 and "X: is not mapped" in pf[0], "preflight: X: missing is reported when the hook needs it")
P.X_DRIVE = real_x
pa = P.preflight(str(EX), False, "Alisia")
check(P.preflight(str(EX), False, "Taylor") == [] and len(pa) == 1 and "does not exist" in pa[0],
      "preflight: Taylor ok; Alisia stops on the missing folder")
make_ready(NAMES[5], extra=[("2026-11-30 20:30:00", "[AGENT] Curator error: boom")])
rows5 = P.poll(TD)
check(rows5[5][3] == "HOLD", "a curator error makes the session HOLD")
calls.clear()
pushed, not_pushed, errors = P.push_rows(TD, rows5, True, str(EX), False,
                                         runner=lambda n, w, d: (calls.append(n), 0)[1])
check(NAMES[5] not in calls and len(calls) == 43 and any(n == NAMES[5] for n, _, _ in not_pushed),
      "HOLD is not pushed and is listed")
make_ready(NAMES[5], n=15)
try:
    P.main(["--status", "--only", "Bob"])
    check(False, "--only with an unknown reviewer exits")
except SystemExit as e:
    check("not one of" in str(e), "--only with an unknown reviewer exits")

print("\n5. end to end, dry run: REAL push_review_bundle.py --dry-run")
ex_before, markers = tree(EX), [n for n in NAMES if (TD / n / "review_assigned.txt").exists()]
check(markers == [], "no marker on the 44 before")
rc = P.main(["--dry-run", "--log", str(TMP / "dry.log")])
close_log()
dry = (TMP / "dry.log").read_text()
check(rc == 0 and "would push 44 of 44" in dry, f"exit 0, would push 44 of 44 (rc {rc})")
check(tree(EX) == ex_before, "temp exchange unchanged")
check(not any((TD / n / "review_assigned.txt").exists() for n in NAMES), "no marker written")
check(dry.count("NOTE: a real push would stop here") == 4, "the 4 Alisia sessions carry the missing-folder note")

print("\n6. end to end: REAL push_review_bundle.py into the temp exchange")
rc = P.main(["--log", str(TMP / "e2e.log")])
close_log()
e2e = (TMP / "e2e.log").read_text()
check(rc == 3, f"exit 3: the Alisia sessions did not go (got {rc})")
got = sorted(p.name for p in (EX / "outbox" / "Taylor" / "vCA1" / "3odor").iterdir())
check(len(got) == 40 and got == sorted(n for n in NAMES if WHO[n] == "Taylor"),
      f"outbox/Taylor holds exactly its {len(got)} sessions")
check(sorted(p.name for p in (EX / "outbox").iterdir()) == ["Taylor"],
      "outbox/Alisia still not created, no other reviewer folder appeared")
ok_mark = all(((P.read_assignment(TD / n) or {}).get("to") == "Taylor") for n in NAMES if WHO[n] == "Taylor")
check(ok_mark, "40 local markers to Taylor")
check(not any((TD / n / "review_assigned.txt").exists() for n in NAMES if WHO[n] == "Alisia"),
      "no marker on the 4 Alisia sessions")
one = NAMES[0]
dest = EX / "outbox" / WHO[one] / "vCA1" / "3odor" / one
want = sorted([one + ".mat", "review_neuron.mat", "Cn.mat", "pnr.mat", "Ybg_weights.mat",
               "review_report.pdf", "review_summary.txt", "run_final_review.m"])
check(sorted(p.name for p in dest.iterdir()) == want, "a bundle has the 8 expected files")
check(all((dest / f).read_bytes() == (TD / one / f).read_bytes() for f in want if f != "run_final_review.m"),
      "bundle files are byte-identical copies")
check(list((TMP / "forcnmfe").iterdir()) == [], "for-CNMFe: unmapped folder not created, no tif copied")
check(e2e.count("PUSH ERROR Alisia") == 4 and "pushed 40 of 44" in e2e, "summary: 40 pushed, 4 Alisia errors")
check(all(ord(c) < 128 for c in e2e + dry), "logs are ASCII")

print("\n7. the operator creates outbox/Alisia; --only Alisia; then a full re-run")
(EX / "outbox" / "Alisia").mkdir()                     # the operator's step, in the temp tree
rc = P.main(["--only", "Alisia", "--log", str(TMP / "alisia.log")])
close_log()
got = sorted(p.name for p in (EX / "outbox" / "Alisia" / "vCA1" / "3odor").iterdir())
check(rc == 0 and got == sorted(n for n in NAMES if WHO[n] == "Alisia"), "4 pushed to outbox/Alisia, exit 0")
check(all(((P.read_assignment(TD / n) or {}).get("to") == WHO[n]) for n in NAMES), "all 44 markers right")
ex_before = tree(EX)
rc = P.main(["--log", str(TMP / "again.log")])
close_log()
again = (TMP / "again.log").read_text()
check(rc == 0 and "pushed 0 of 44" in again and again.count("NOT pushed") == 44 and tree(EX) == ex_before,
      "second full run: all 44 are OUT, nothing pushed again, exchange unchanged")

print(f"\ntemp tree left for inspection: {TMP}")
print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
