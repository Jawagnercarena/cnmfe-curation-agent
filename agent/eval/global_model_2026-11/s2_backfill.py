"""
s2_backfill.py -- CNN inputs for the frozen sessions labelled since September.

Two existing, UNCHANGED tools do the work; this script only lists, guards,
launches and verifies:
  ../algo_bakeoff_2026-09/extract_backfill.m   review_neuron.mat -> one
      <data parent>/<AREA>/.feature_expansion/<task>__<session>.mat per agent
      session (new files only: it skips an existing output)
  ../algo_bakeoff_2026-09/prep_raw_corpus2.py  -> one corpus .h5 per area under
      <out root>/<AREA>/.feature_expansion/_raw_corpus/

Writes: results/backfill/ and results/bakeoff_bridge/ beside this file, plus
the two kinds of NEW files above under the local data root.  Nothing is
overwritten or removed anywhere: an existing extraction is skipped by the .m,
and --corpus refuses to start when its target .h5 exists (h5py opens with "w").
No server path is read or written.

Sub-commands (one per call):
  --list                      agent sessions of the freeze without an extraction
  --trial --scratch DIR       first outing: one session per area copied into DIR,
                              MATLAB run with CNMFE_DATA_PARENT=DIR
  --run                       the real MATLAB run (refused when 2 MATLAB runs are active)
  --verify [--scratch DIR]    every listed session has an output that matches its review set
  --corpus --tag T --python EXE [--out-root DIR] [--limit N]
  --verify-corpus --tag T [--out-root DIR]     (needs h5py: run it with the ACORN python)
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

OUT = gm.RESULTS / "backfill"
BRIDGE = gm.RESULTS / "bakeoff_bridge"
SEPT_TAG = {"BLA": "v2", "vCA1": "v3", "DG_AL": ""}       # the corpora the September CNN used
MAX_MATLAB_RUNS = 2


def log(msg=""):
    print("[%s] %s" % (dt.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def fwd(p) -> str:
    return str(p).replace("\\", "/")


def missing_extractions(area):
    """Frozen agent sessions (task/session) with no .feature_expansion extraction."""
    rt = gm.rtlib()
    P = gm.load_pool(area)
    names = [str(n) for n in P["s_name"][~P["s_is_bs"]]]
    return [n for n in names if not (rt.EXT[area] / (rt.key(n) + ".mat")).exists()]


def list_file(area) -> Path:
    return OUT / ("backfill_%s_sessions.txt" % area)


def read_list(area):
    p = list_file(area)
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text(encoding="ascii").splitlines() if ln.strip()]


def do_list():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for area in gm.AREAS:
        miss = missing_extractions(area)
        n_ag = int((~gm.load_pool(area)["s_is_bs"]).sum())
        log("%-6s %d of %d frozen agent sessions have no extraction" % (area, len(miss), n_ag))
        p = list_file(area)
        if p.exists():
            log("       list file exists, kept as it is: %s (%d lines)" % (p.name, len(read_list(area))))
        elif miss:
            p.write_text("\n".join(miss) + "\n", encoding="ascii")
            log("       wrote %s" % p)
        total += len(miss)
    log("total without an extraction now: %d" % total)


def matlab_runs():
    """Number of MATLAB runs: MATLAB.exe processes whose parent is not MATLAB.exe,
    the VS Code language-server session left out.  An unreadable command line
    (elevated process, e.g. a watcher's job) counts as a run."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='MATLAB.exe'\" | "
          "Select-Object ProcessId, ParentProcessId, CommandLine | ConvertTo-Json -Compress")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       timeout=120)
    txt = r.stdout.strip()
    if not txt:
        return 0
    procs = json.loads(txt)
    if isinstance(procs, dict):
        procs = [procs]
    pids = {p["ProcessId"] for p in procs}
    roots = [p for p in procs if p["ParentProcessId"] not in pids]
    return sum(1 for p in roots if ".vscode" not in (p.get("CommandLine") or ""))


def freeze_guard():
    bad = False
    for area in gm.AREAS:
        r = gm.check_disk(area)
        if r["missing"] or r["changed"]:
            log("%s: frozen sessions moved: missing %s changed %s" % (area, r["missing"], r["changed"]))
            bad = True
        if r["extra"]:
            log("%s: %d session(s) labelled after the freeze (not part of this experiment)"
                % (area, len(r["extra"])))
    if bad:
        log("REFUSED: the frozen pool no longer matches the disk")
        sys.exit(2)


def run_matlab(lists: dict, data_parent, logfile: Path):
    _p = str(gm.AGENT)
    if _p not in sys.path:
        sys.path.insert(0, _p)
    from local_config import MATLAB_EXE
    n = matlab_runs()
    log("MATLAB runs active now: %d (limit %d including this one)" % (n, MAX_MATLAB_RUNS))
    if n >= MAX_MATLAB_RUNS:
        log("REFUSED: %d MATLAB runs are already active" % n)
        sys.exit(2)
    calls = "; ".join("extract_backfill('%s', '%s')" % (a, fwd(p)) for a, p in lists.items())
    script = "cd('%s'); %s" % (fwd(gm.BAKEOFF), calls)
    assert "%" not in script
    env = os.environ.copy()
    if data_parent is not None:
        env["CNMFE_DATA_PARENT"] = fwd(data_parent)
    log("MATLAB -batch: %s" % script)
    log("CNMFE_DATA_PARENT: %s" % env.get("CNMFE_DATA_PARENT", "(unset: the .m default)"))
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "w", encoding="ascii", errors="replace") as fh:
        r = subprocess.run([str(MATLAB_EXE), "-batch", script], env=env, stdout=fh,
                           stderr=subprocess.STDOUT)
    log("MATLAB exit code %d (a zero does not mean every session worked); log %s" % (r.returncode, logfile))
    for ln in logfile.read_text(encoding="ascii", errors="replace").splitlines():
        if "done:" in ln or "FAILED" in ln or "extracting" in ln:
            log("   " + ln.strip())


def verify_outputs(ext_root=None, only=None) -> bool:
    """Every listed session has an output whose footprints and traces match the
    frozen review set.  ext_root: <data parent> of a trial (default: the real one)."""
    import scipy.io as sio
    rt = gm.rtlib()
    ok = True
    for area in gm.AREAS:
        names = read_list(area) if only is None else only.get(area, [])
        if not names:
            continue
        P = gm.load_pool(area)
        idx = {str(n): i for i, n in enumerate(P["s_name"])}
        ext_dir = rt.EXT[area] if ext_root is None else Path(ext_root) / area / ".feature_expansion"
        n_good = 0
        for n in names:
            p = ext_dir / (rt.key(n) + ".mat")
            if not p.exists():
                log("%s MISSING output: %s" % (area, n))
                ok = False
                continue
            i = idx[n]
            n_rev = int(P["s_n_cand"][i] - P["s_n_unrev"][i])
            m = sio.loadmat(str(p))
            A, C = m["A"], m["C_raw"]
            d1, d2 = int(np.asarray(m["d1"]).flat[0]), int(np.asarray(m["d2"]).flat[0])
            good = (A.shape[1] == n_rev and C.shape[0] == n_rev and A.shape[0] == d1 * d2
                    and np.isfinite(np.asarray(C)).all())
            if not good:
                log("%s BAD %s: A %s, C_raw %s, d1*d2 %d, review set %d"
                    % (area, n, A.shape, C.shape, d1 * d2, n_rev))
                ok = False
            n_good += int(good)
        log("%-6s %d of %d listed sessions have a matching output in %s" % (area, n_good, len(names), ext_dir))
    return ok


def do_trial(scratch: Path):
    """One session per area, copied into a scratch data parent."""
    rt = gm.rtlib()
    scratch = Path(scratch)
    lists, only = {}, {}
    for area in gm.AREAS:
        names = read_list(area)
        if not names:
            continue
        n = names[0]
        src = rt.DATA_ROOT[area] / n
        dst = scratch / area / n
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("review_neuron.mat", "Cn.mat"):
            if (src / f).exists() and not (dst / f).exists():
                shutil.copy2(str(src / f), str(dst / f))
        lf = scratch / ("trial_%s.txt" % area)
        lf.write_text(n + "\n", encoding="ascii")
        lists[area], only[area] = lf, [n]
        log("%s trial session: %s" % (area, n))
    run_matlab(lists, scratch, scratch / "matlab_trial.log")
    good = verify_outputs(ext_root=scratch, only=only)
    log("TRIAL %s" % ("PASSED" if good else "FAILED"))
    sys.exit(0 if good else 1)


def do_run():
    freeze_guard()
    lists = {a: list_file(a) for a in gm.AREAS if read_list(a)}
    if not lists:
        log("nothing listed; run --list first")
        sys.exit(2)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_matlab(lists, None, OUT / ("matlab_%s.log" % stamp))
    good = verify_outputs()
    log("BACKFILL %s" % ("VERIFIED" if good else "INCOMPLETE -- see above"))
    sys.exit(0 if good else 1)


def corpus_path(root, area, tag, limit=0) -> Path:
    name = "%s_raw_corpus%s%s.h5" % (area, "_" + tag if tag else "", "_first%d" % limit if limit else "")
    return Path(root) / area / ".feature_expansion" / "_raw_corpus" / name


def do_corpus(tag, python_exe, out_root, limit, areas):
    rt = gm.rtlib()
    freeze_guard()
    real = out_root is None
    root = rt.DATA_PARENT if real else Path(out_root)
    bridge = BRIDGE if real else Path(out_root) / "_bridge"
    (bridge / "r2").mkdir(parents=True, exist_ok=True)
    for area in areas:
        tgt = corpus_path(root, area, tag, limit)
        if tgt.exists():
            log("REFUSED: %s exists; a corpus is never overwritten (choose another --tag)" % tgt)
            sys.exit(2)
    env = os.environ.copy()
    env["BAKEOFF_RESULTS"] = str(bridge)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for area in areas:
        cmd = [python_exe, "-B", str(gm.BAKEOFF / "prep_raw_corpus2.py"), "--area", area, "--tag", tag,
               "--patch", "32", "--out-root", str(root)]
        if limit:
            cmd += ["--limit", str(limit)]
        log("corpus %s: %s" % (area, " ".join(cmd)))
        lf = bridge / ("prep_%s_%s.log" % (area, tag))
        with open(lf, "w", encoding="ascii", errors="replace") as fh:
            r = subprocess.run(cmd, env=env, cwd=str(gm.BAKEOFF), stdout=fh, stderr=subprocess.STDOUT)
        tail = lf.read_text(encoding="ascii", errors="replace").splitlines()[-3:]
        for ln in tail:
            log("   " + ln)
        if r.returncode != 0 or not corpus_path(root, area, tag, limit).exists():
            log("corpus %s FAILED (exit %d); log %s" % (area, r.returncode, lf))
            sys.exit(1)
    log("corpus build done; now run --verify-corpus --tag %s with the same python" % tag)


def _load_h5(p: Path, with_data: bool):
    import h5py
    with h5py.File(p, "r") as h:
        d = {k: h[k][:] for k in ("sess_idx", "cand_idx", "y", "reviewed", "is_bootstrap", "trace_offsets")}
        if "nb_row" in h:
            d["nb_row"] = h["nb_row"][:]
        d["sessions"] = [s.decode() if isinstance(s, bytes) else str(s) for s in h["sessions"][:]]
        if with_data:
            d["images"] = h["images"][:]
            d["trace_data"] = h["trace_data"][:]
    return d


def do_verify_corpus(tag, out_root, limit, areas):
    rt = gm.rtlib()
    real = out_root is None
    root = rt.DATA_PARENT if real else Path(out_root)
    bridge = BRIDGE if real else Path(out_root) / "_bridge"
    report, ok = {}, True
    for area in areas:
        p = corpus_path(root, area, tag, limit)
        H = _load_h5(p, with_data=True)
        man = json.loads((bridge / "r2" / ("raw_corpus_%s_%s_manifest.json" % (area, tag))).read_text())
        n_empty = {s["name"]: int(s["n_empty"]) for s in man["sessions"]}
        P = gm.load_pool(area)
        frozen = {str(n): i for i, n in enumerate(P["s_name"])}
        starts = np.r_[0, np.cumsum(P["s_n_cand"])].astype(int)
        skipped_frozen = [s["name"] for s in man["skipped"] if s["name"] in frozen]
        by_sess = {}
        for r, (si, ci) in enumerate(zip(H["sess_idx"], H["cand_idx"])):
            by_sess.setdefault(H["sessions"][int(si)], {})[int(ci)] = r
        bad, n_rows_frozen, n_missing_unexplained, n_extra_unreviewed, n_label = [], 0, 0, 0, 0
        todo = [n for n in frozen if (not limit or n in by_sess)]
        for n in todo:
            i = frozen[n]
            rows = np.arange(starts[i], starts[i + 1])
            expect = np.ones(len(rows), bool) if P["s_is_bs"][i] else P["rev"][rows]
            got = by_sess.get(n, {})
            have = np.array([c in got for c in range(len(rows))])
            miss = int((expect & ~have).sum())
            extra = int((~expect & have).sum())
            lab = 0
            for c, r in got.items():
                if c < len(rows):
                    lab += int(int(H["y"][r]) != int(P["y"][rows[c]]) or bool(H["reviewed"][r]) != bool(P["rev"][rows[c]]))
            n_rows_frozen += int((expect & have).sum())
            n_extra_unreviewed += extra
            n_label += lab
            if miss != n_empty.get(n, -1) or extra or lab:
                n_missing_unexplained += max(0, miss - max(n_empty.get(n, 0), 0))
                bad.append({"session": n, "expected_rows_missing": miss, "empty_footprints_in_manifest": n_empty.get(n),
                            "rows_for_unreviewed": extra, "label_or_reviewed_mismatch": lab})
        nb_ok = True
        if "nb_row" in H:
            nb = H["nb_row"]
            nb_ok = bool(np.all((nb == -1) | (H["sess_idx"][np.clip(nb, 0, None)] == H["sess_idx"])))
        # parity with the corpus the September CNN used
        par = {"reference": None}
        sp = corpus_path(rt.DATA_PARENT, area, SEPT_TAG[area])
        if sp.exists():
            S = _load_h5(sp, with_data=True)
            s_by = {}
            for r, (si, ci) in enumerate(zip(S["sess_idx"], S["cand_idx"])):
                s_by.setdefault(S["sessions"][int(si)], {})[int(ci)] = r
            same, diff = 0, []
            for n in sorted(set(s_by) & set(by_sess)):
                a_rows, b_rows = s_by[n], by_sess[n]
                if set(a_rows) != set(b_rows):
                    diff.append({"session": n, "what": "row set %d vs %d" % (len(a_rows), len(b_rows))})
                    continue
                ra = np.array([a_rows[c] for c in sorted(a_rows)])
                rb = np.array([b_rows[c] for c in sorted(a_rows)])
                ch = [bool(np.array_equal(S["images"][ra][:, k], H["images"][rb][:, k])) for k in range(3)]
                tr_same = all(np.array_equal(S["trace_data"][S["trace_offsets"][x]:S["trace_offsets"][x + 1]],
                                             H["trace_data"][H["trace_offsets"][y]:H["trace_offsets"][y + 1]])
                              for x, y in zip(ra, rb))
                if all(ch) and tr_same:
                    same += 1
                else:
                    diff.append({"session": n, "what": "own %s, Cn %s, others %s, traces %s"
                                 % (ch[0], ch[1], ch[2], tr_same)})
            par = {"reference": sp.name, "sessions_in_both": same + len(diff), "identical": same, "different": diff}
        area_ok = (not skipped_frozen and not bad and man["totals"]["join_ok"] and nb_ok)
        ok = ok and area_ok
        report[area] = {"corpus": str(p), "rows": int(len(H["y"])), "sessions": len(H["sessions"]),
                        "frozen_sessions_checked": len(todo), "frozen_rows_joined": n_rows_frozen,
                        "frozen_sessions_skipped_by_builder": skipped_frozen, "problems": bad,
                        "join_ok": bool(man["totals"]["join_ok"]), "neighbours_in_session": nb_ok,
                        "sessions_not_in_freeze": sorted(set(by_sess) - set(frozen)),
                        "september_parity": par, "ok": bool(area_ok)}
        log("%-6s %s: %d rows, %d sessions; frozen sessions checked %d, rows joined %d; skipped by the builder %d; "
            "sessions with a problem %d; join_ok %s; neighbours in-session %s -> %s"
            % (area, p.name, len(H["y"]), len(H["sessions"]), len(todo), n_rows_frozen, len(skipped_frozen),
               len(bad), man["totals"]["join_ok"], nb_ok, "OK" if area_ok else "FAILED"))
        for b in bad[:10]:
            log("      %s" % b)
        if par["reference"]:
            log("       parity with %s: %d sessions in both, %d identical, %d different"
                % (par["reference"], par["sessions_in_both"], par["identical"], len(par["different"])))
            for d in par["different"][:12]:
                log("         %s: %s" % (d["session"], d["what"]))
    if real and not limit:
        (gm.RESULTS / "corpus").mkdir(parents=True, exist_ok=True)
        (gm.RESULTS / "corpus" / ("verify_%s.json" % tag)).write_text(json.dumps(report, indent=1), encoding="ascii")
    log("CORPUS VERIFY %s" % ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    for f in ("list", "trial", "run", "verify", "corpus", "verify-corpus"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--scratch", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--python", default="")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--areas", default=",".join(gm.AREAS))
    a = ap.parse_args()
    areas = [x for x in a.areas.split(",") if x]
    out_root = a.out_root or None
    if a.list:
        do_list()
    elif a.trial:
        if not a.scratch:
            ap.error("--trial needs --scratch DIR")
        do_trial(Path(a.scratch))
    elif a.run:
        do_run()
    elif a.verify:
        good = verify_outputs(ext_root=a.scratch or None)
        sys.exit(0 if good else 1)
    elif a.corpus:
        if not (a.tag and a.python):
            ap.error("--corpus needs --tag and --python")
        do_corpus(a.tag, a.python, out_root, a.limit, areas)
    elif getattr(a, "verify_corpus"):
        if not a.tag:
            ap.error("--verify-corpus needs --tag")
        do_verify_corpus(a.tag, out_root, a.limit, areas)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
