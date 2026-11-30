"""Temp-dir test for plan_exchange_cleanup.py.

Builds a fake exchange (inbox + outbox), a fake DATA_PARENT and a fake backup
mirror under one temp folder, one session per classification rule, then runs
`plan` and `verify`.  Every file of the three trees is hashed before and after:
the exchange and the mirror must not change at all, and DATA_PARENT may gain
only the run folder under .exchange_cleanup/.  Then the operator block that
verify prints is run for real with Windows PowerShell on the TEMP exchange
(one listed folder already gone, one holding an open file) and must delete
exactly the listed folders.  The real server, data tree and mirror are never
touched.
"""
import argparse
import base64
import csv
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_exchange_cleanup as pec

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def put(p: Path, data: bytes):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def snapshot(root: Path):
    out = {}
    for dp, _, names in os.walk(root):
        for n in names:
            f = Path(dp) / n
            out[str(f.relative_to(root))] = hashlib.md5(f.read_bytes()).hexdigest()
    return out


def run_ps(code: str) -> str:
    """Run a PowerShell block (temp tree only) and return its console output."""
    enc = base64.b64encode(code.encode("utf-16-le")).decode("ascii")
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                       capture_output=True, text=True, timeout=300)
    # Without a console, PowerShell also serializes Write-Host records to stderr as
    # CLIXML; the readable lines are on stdout.  Show stderr only on a real failure.
    if p.returncode != 0:
        print(p.stderr)
    return p.stdout


def run(fn, ns):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = fn(ns)
    return rc, buf.getvalue()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pec_test_"))
    EX, DATA, MIR = tmp / "exchange", tmp / "data", tmp / "mirror"
    T = DATA / "AREA" / "task"
    IN = EX / "inbox" / "Rev" / "AREA" / "task"
    OUT = EX / "outbox" / "Rev" / "AREA" / "task"
    LAB = b"labels-v1"

    def local(name, labels=LAB, rn=None, base=T, tif=True):
        d = base / name
        put(d / "review_neuron.mat", rn or (b"RN-" + name.encode()))
        put(d / "candidate_features.npz", b"feat")
        if labels is not None:
            put(d / "labels.mat", labels)
            put(d / "neuron.mat", b"final-" + name.encode())
            put(d / "labels_provenance.txt", b"reviewer: Other\n")
        if tif:
            put(d / f"{name}.tif", b"movie-tif")
        return d

    def ret(name, labels=LAB, base=IN, extra=()):
        d = base / name
        put(d / "review_neuron.mat", b"RN-" + name.encode())
        if labels is not None:
            put(d / "labels.mat", labels)
            put(d / "neuron.mat", b"final-" + name.encode())
        for rel, data in extra:
            put(d / rel, data)
        return d

    def bundle(name, rn=None, base=OUT, extra=()):
        d = base / name
        put(d / "review_neuron.mat", rn or (b"RN-" + name.encode()))
        put(d / "run_final_review.m", b"x")
        put(d / f"{name}.mat", b"movie-mat-in-bundle")
        for rel, data in extra:
            put(d / rel, data)
        return d

    # S1 integrated return + reviewed bundle -> DELETE both
    local("S1"); ret("S1"); bundle("S1")
    # S2 not ingested, local unlabelled -> KEEP; its bundle identical -> KEEP (out for review)
    local("S2", labels=None); ret("S2", labels=b"labels-new"); bundle("S2")
    # S3 partial return (0-byte labels), local unlabelled -> KEEP PARTIAL
    local("S3", labels=None); ret("S3", labels=b"")
    # S4 operator set aside, labels differ, local labelled -> DECIDE
    local("S4"); ret("S4", labels=b"labels-stale", base=EX / "inbox" / "Rev" / ".stale_x")
    # S5 ingested but holds a server-only file -> DECIDE
    local("S5"); ret("S5", extra=[("notes_only_here.txt", b"only")])
    # S6 integrated but the local session is not fully on the mirror -> KEEP HOLD
    local("S6"); ret("S6")
    # S7 integrated with exempt extras + nested park dir present locally -> DELETE
    d7 = local("S7")
    put(d7 / ".gsig9_wrongparams" / "neuron.mat", b"park")
    ret("S7", extra=[("red_guide.png", b"guide"), ("S7.mat", b"movie-mat"), (".DS_Store", b"j"),
                     (".gsig9_wrongparams/neuron.mat", b"park")])
    # S8 labels equal a parked .rereview copy (live labels differ) -> DELETE
    d8 = local("S8", labels=b"labels-live")
    put(d8 / ".rereview" / "2026-01-01_Rev" / "labels.mat", b"labels-parked")
    put(d8 / ".rereview" / "2026-01-01_Rev" / "neuron.mat", b"final-S8")
    put(d8 / ".rereview" / "2026-01-01_Rev" / "returned.txt", b"reviewer: Rev\nparked_at: 2026-01-01\n")
    ret("S8", labels=b"labels-parked")
    # S9 not ingested, local labelled by someone else -> DECIDE
    local("S9"); ret("S9", labels=b"labels-other")
    # S10 return without area/task levels, integrated -> DELETE
    local("S10"); ret("S10", base=EX / "inbox" / "Rev")
    # S11 training sandbox -> KEEP
    local("S11"); ret("S11", extra=[("TRAINING_SESSION.txt", b"t")])
    # S12 stale bundle: local re-run, unlabelled -> DECIDE
    local("S12", labels=None, rn=b"RN-S12-rerun"); bundle("S12")
    # OLDNAME bundle = renamed S13 (identical review_neuron.mat), labelled -> DELETE
    local("S13", rn=b"RN-S13-shared"); bundle("OLDNAME", rn=b"RN-S13-shared")
    # S14 retired locally, never reviewed -> DECIDE
    local("S14", labels=None, base=DATA / "AREA" / ".excluded" / "task"); bundle("S14")
    # S15 no local session at all -> KEEP
    bundle("S15", rn=b"RN-unique-nowhere")
    # S16 re-review bundle with an open request -> KEEP
    d16 = local("S16")
    put(d16 / ".rereview" / "request.txt", b"assignee: Rev\nrequested: 2026-01-01 10:00\n")
    bundle("S16", extra=[("REREVIEW_SESSION.txt", b"r")])
    # S17 integrated but a server file is fresh -> KEEP HOLD (age)
    local("S17"); ret("S17")
    # S18 park-prefixed outbox folder of a labelled session -> DELETE (prefix stripped)
    local("AVG5x-TSeries-S18"); bundle(".stale_mincorr_AVG5x-TSeries-S18")
    # loose junk at the top
    put(EX / "inbox" / ".DS_Store", b"j")
    put(EX / "inbox" / "Rev" / "labels.mat", b"stray")   # must not swallow inbox/Rev

    shutil.copytree(DATA, MIR)
    put(T / "S6" / "added_after_backup.txt", b"new")     # not on the mirror
    old = time.time() - 30 * 86400
    for dp, _, names in os.walk(EX):
        for n in names:
            os.utime(Path(dp) / n, (old, old))
    os.utime(IN / "S17" / "labels.mat", None)           # fresh

    ex0, data0, mir0 = snapshot(EX), snapshot(DATA), snapshot(MIR)
    ns = argparse.Namespace(exchange=str(EX), data_parent=str(DATA), mirror=str(MIR), min_age_days=7.0)
    rc, out = run(pec.cmd_plan, ns)
    runs = list((DATA / pec.RUN_DIRNAME).iterdir())
    check(len(runs) == 1, "plan made exactly one run folder")
    run_dir = runs[0]
    rows = list(csv.DictReader(open(run_dir / "sessions.csv", encoding="utf-8")))
    got = {(r["top"], Path(r["path"]).name): r for r in rows}

    expect = {
        ("inbox", "S1"): "DELETE", ("outbox", "S1"): "DELETE",
        ("inbox", "S2"): "KEEP", ("outbox", "S2"): "KEEP",
        ("inbox", "S3"): "KEEP", ("inbox", "S4"): "DECIDE", ("inbox", "S5"): "DECIDE",
        ("inbox", "S6"): "KEEP", ("inbox", "S7"): "DELETE", ("inbox", "S8"): "DELETE",
        ("inbox", "S9"): "DECIDE", ("inbox", "S10"): "DELETE", ("inbox", "S11"): "KEEP",
        ("outbox", "S12"): "DECIDE", ("outbox", "OLDNAME"): "DELETE", ("outbox", "S14"): "DECIDE",
        ("outbox", "S15"): "KEEP", ("outbox", "S16"): "KEEP", ("inbox", "S17"): "KEEP",
        ("outbox", ".stale_mincorr_AVG5x-TSeries-S18"): "DELETE",
    }
    check(len(rows) == len(expect), f"{len(expect)} session folders found (got {len(rows)})")
    for k, b in expect.items():
        r = got.get(k)
        check(r is not None and r["bucket"] == b,
              f"{k[0]}/{k[1]} -> {b}" + ("" if r is None else f" (got {r['bucket']}: {r['reason'][:70]})"))
    check("PARTIAL" in got[("inbox", "S3")]["reason"], "S3 reason names the partial return")
    check("mirror" in got[("inbox", "S6")]["reason"], "S6 held by the mirror gate")
    check("changed" in got[("inbox", "S17")]["reason"], "S17 held by the age gate")
    check("renamed" in got[("outbox", "OLDNAME")]["match"], "OLDNAME matched by review_neuron.mat")
    check(got[("inbox", "S7")]["n_files"] == "7", "S7 counts its nested park dir as part of it")
    check(got[("outbox", ".stale_mincorr_AVG5x-TSeries-S18")]["match"] == "name",
          "park-prefixed outbox folder matched by name after stripping the prefix")
    so = list(csv.DictReader(open(run_dir / "server_only.csv", encoding="utf-8")))
    check([r["file"] for r in so if r["server_dir"].endswith("S5")] == ["notes_only_here.txt"],
          "S5's server-only file listed")
    check(snapshot(EX) == ex0, "plan: exchange unchanged")
    check(snapshot(MIR) == mir0, "plan: mirror unchanged")
    d1 = snapshot(DATA)
    check({k for k in d1 if k not in data0} == {k for k in d1 if k.startswith(pec.RUN_DIRNAME)}
          and all(d1[k] == v for k, v in data0.items()), "plan: data tree gained only the run folder")

    # verify: all DELETE rows pass; then one changes and one loses its local labels
    vns = argparse.Namespace(exchange=str(EX), data_parent=str(DATA), mirror=str(MIR), run_dir=str(run_dir))
    rc, out = run(pec.cmd_verify, vns)
    ver = (run_dir / "delete_verified.txt").read_text(encoding="utf-8").split()
    n_del = sum(1 for b in expect.values() if b == "DELETE")
    check(rc == 0 and len(ver) == n_del, f"verify: all {n_del} DELETE folders verified (got {len(ver)}, rc {rc})")
    check("Remove-Item" in out and "OPERATOR-RUN" in out, "verify prints the operator command")
    ex1 = snapshot(EX)
    check(ex1 == ex0, "verify: exchange unchanged")

    # a reviewer drops a new file into an inbox folder after the plan
    put(IN / "S1" / "late_file.txt", b"late")
    ex2 = snapshot(EX)
    rc, out = run(pec.cmd_verify, vns)
    ver = (run_dir / "delete_verified.txt").read_text(encoding="utf-8").split()
    check(rc == 1 and str(IN / "S1") not in ver and len(ver) == n_del - 1,
          "verify: a folder that changed after the plan is held back")
    check(snapshot(EX) == ex2, "verify (2): exchange unchanged")
    check(snapshot(MIR) == mir0, "verify: mirror unchanged")

    # the printed operator block, run for real on the TEMP tree with Windows PowerShell:
    # one listed folder is already gone, one holds an open file (Windows refuses the delete)
    ver = [p for p in (run_dir / "delete_verified.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    k = len(ver)
    shutil.rmtree(ver[0])
    locked = open(Path(ver[1]) / "review_neuron.mat", "rb")
    before = snapshot(EX)
    prefixes = tuple(str(Path(p).relative_to(EX)) + os.sep for p in ver)
    code = pec.operator_command(run_dir)
    out1 = run_ps(code)
    print("    " + "\n    ".join(out1.strip().splitlines()[-3:]))
    check(f"[1/{k}]" in out1 and f"[{k}/{k}]" in out1, "operator block shows progress [i/n]")
    check("already gone, skipped" in out1, "operator block reports the already-gone folder")
    check("FAILED" in out1, "operator block reports the folder it could not delete")
    check(f"Done: {k - 2} deleted, 1 already gone, 1 failed." in out1, "operator block prints the total")
    check(all(not Path(p).exists() for p in ver[2:]) and Path(ver[1]).exists(),
          "listed folders deleted, the locked one still there")
    after = snapshot(EX)
    outside_before = {f: h for f, h in before.items() if not f.startswith(prefixes)}
    outside_after = {f: h for f, h in after.items() if not f.startswith(prefixes)}
    check(outside_after == outside_before, "operator block: nothing outside the listed folders changed")
    locked.close()
    out2 = run_ps(code)
    check(f"Done: 1 deleted, {k - 1} already gone, 0 failed." in out2,
          "second run: deletes the unlocked folder, skips the rest")
    log = (run_dir / "delete_log.txt").read_text(encoding="utf-8").splitlines()
    check(len(log) == 2 * k and sum(l.startswith("deleted ") for l in log) == k - 1
          and sum(l.startswith("already gone ") for l in log) == k
          and sum(l.startswith("FAILED ") for l in log) == 1, "delete_log.txt: one line per folder per run")
    check(snapshot(EX) == outside_before, "after both runs only the unlisted files remain, unchanged")

    # no mirror configured -> nothing can be a DELETE
    shutil.rmtree(DATA / pec.RUN_DIRNAME)
    ns2 = argparse.Namespace(exchange=str(EX), data_parent=str(DATA), mirror="", min_age_days=7.0)
    run(pec.cmd_plan, ns2)
    run_dir2 = next((DATA / pec.RUN_DIRNAME).iterdir())
    rows2 = list(csv.DictReader(open(run_dir2 / "sessions.csv", encoding="utf-8")))
    check(not any(r["bucket"] == "DELETE" for r in rows2), "no mirror set -> no DELETE rows")

    shutil.rmtree(tmp)
    print(f"\n{'ALL PASSED' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
