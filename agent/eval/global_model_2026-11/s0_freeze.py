"""
s0_freeze.py -- freeze the three-area pool and run the reproduction gate.

Reads D:\\Julian_CNMFe through the trainer's own functions (gm_lib.read_live),
writes ONLY <out>/pool_<AREA>.npz and <out>/manifest.json (default
results/freeze/ beside this file).  Write-once: it refuses to run when the
manifest already exists.  The duplicate cache of a session is never written
(_agent_duplicate_mask(write_cache=False)).

Gate (BLA, vCA1), xgboost unpinned as in the trainer:
  1. train_classifier._agent_pool_eval on the live records reproduces the
     deployed joblib's stored agent_pool_eval (counts exact, AUC to 1e-12);
  2. gm_lib.run_area(view S, seed 42) on the FROZEN npz reproduces that
     evaluation's out-of-fold scores exactly (max |diff| = 0).
DG_AL has no stored evaluation (stale joblib); it is frozen and counted only.

Usage:
  python s0_freeze.py [--out DIR]      freeze + gate
  python s0_freeze.py --check          compare the frozen sessions with the disk
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402


def log(msg=""):
    print(msg, flush=True)


def joblib_meta(area):
    import joblib
    p = gm.AGENT / "model" / area / "classifier.joblib"
    m = joblib.load(p)
    ev = m.get("agent_pool_eval")
    meta = {"path": str(p), "sha256": gm.sha256_file(p),
            "mtime": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
            "n_sessions": int(m.get("n_sessions")), "n_features": int(m.get("n_features")),
            "reject_threshold": float(m.get("reject_threshold")), "model_type": str(m.get("model_type")),
            "agent_weight": float(m.get("agent_weight")),
            "agent_pool_eval": None}
    if ev:
        meta["agent_pool_eval"] = {k: v for k, v in ev.items() if not isinstance(v, np.ndarray)}
    return meta


def gate(area, recs, jm, out_dir, tc):
    """Returns (ok, detail)."""
    dep = jm["agent_pool_eval"]
    if dep is None:
        return None, {"note": "joblib has no stored agent_pool_eval; no gate"}
    d = {"n_sessions_pool": len(recs), "n_sessions_joblib": jm["n_sessions"]}
    ok = len(recs) == jm["n_sessions"]
    ev = tc._agent_pool_eval([r["trainer"] for r in recs], jm["model_type"], gm.area_override(area))
    op = tc._operating_point(ev, jm["reject_threshold"])
    pairs = [("n_sessions", ev["n_sessions"], dep["n_sessions"]),
             ("n_rows", ev["n_rows"], dep["n_rows"]), ("n_pos", ev["n_pos"], dep["n_pos"]),
             ("n_reviewed", ev["n_reviewed"], dep["n_reviewed"]),
             ("n_real_below", op["n_real_below"], dep["operating_point"]["n_real_below"]),
             ("n_junk", op["n_junk"], dep["operating_point"]["n_junk"])]
    for k, a, b in pairs:
        d[k] = [int(a), int(b)]
        ok = ok and int(a) == int(b)
    for k in ("auc_full", "auc_reviewed"):
        d[k] = [float(ev[k]), float(dep[k])]
        ok = ok and abs(float(ev[k]) - float(dep[k])) < 1e-12
    d["junk_caught"] = [float(op["junk_caught"]), float(dep["operating_point"]["junk_caught"])]
    ok = ok and abs(d["junk_caught"][0] - d["junk_caught"][1]) < 1e-12
    # the frozen npz + this module's own fold loop against the trainer's scores
    P = gm.load_pool(area, freeze_dir=out_dir)
    mine = gm.run_area(P, "S", 42, n_jobs=-1)
    diff = float(np.nanmax(np.abs(mine - ev["oof"])))
    same_nan = bool((np.isnan(mine) == np.isnan(ev["oof"])).all())
    d["frozen_loop_max_abs_diff"] = diff
    d["frozen_arrays_equal"] = bool((P["y_cv"] == ev["y"]).all() and (P["rev_cv"] == ev["reviewed"]).all()
                                    and (P["dup_cv"] == ev["duplicate"]).all())
    ok = ok and diff == 0.0 and same_nan and d["frozen_arrays_equal"]
    return bool(ok), d


def summarize(area, P):
    cvs = P["cv_s"]
    full = cvs[~P["s_censored"][cvs]]
    coh = np.isin(P["s_animal"], gm.COHORT5)
    new = cvs[~P["s_in_sept"][cvs]]
    return {
        "sessions": int(len(P["s_name"])), "bootstrap": int(P["s_is_bs"].sum()),
        "agent": int((~P["s_is_bs"]).sum()), "testable": int(len(cvs)),
        "untestable_agent": int(len(P["rest_s"])),
        "rows": int(len(P["y"])), "kept": int(P["y"].sum()),
        "testable_rows": int(len(P["cv"])), "testable_kept": int(P["y_cv"].sum()),
        "testable_reviewed": int(P["rev_cv"].sum()), "duplicate_deletes": int(P["dup"].sum()),
        "agent_animals": sorted(set(P["s_animal"][~P["s_is_bs"]].tolist())),
        "animals_all": int(len(set(P["s_animal"].tolist()))),
        "unparsed_animal_sessions": int((P["s_animal"] == "?").sum()),
        "unparsed_animal_agent_sessions": int(((P["s_animal"] == "?") & ~P["s_is_bs"]).sum()),
        "fully_reviewed_testable": int(len(full)), "fully_reviewed_kept": int(P["s_n_pos"][full].sum()),
        "cohort5_testable": int(coh[cvs].sum()),
        "cohort5_fully_reviewed": int(coh[full].sum()),
        "cohort5_fully_reviewed_kept": int(P["s_n_pos"][full[coh[full]]].sum()),
        "in_september_pool": int(P["s_in_sept"].sum()),
        "testable_not_in_september": int(len(new)),
        "testable_not_in_september_kept": int(P["s_n_pos"][new].sum()),
        "width": P["width"], "agent_weight_override": P["override"]}


def do_check():
    bad = False
    for area in gm.AREAS:
        r = gm.check_disk(area)
        log("%-6s missing %d, changed %d, labelled after the freeze (excluded) %d"
            % (area, len(r["missing"]), len(r["changed"]), len(r["extra"])))
        for k in ("missing", "changed"):
            for n in r[k]:
                log("    %s: %s" % (k.upper(), n))
                bad = True
        for n in r["extra"]:
            log("    extra: %s" % n)
    log("CHECK %s" % ("FAILED: the frozen rows no longer match the disk" if bad else "OK"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(gm.FREEZE))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(do_check())
    out = Path(a.out)
    if (out / "manifest.json").exists():
        log("REFUSED: %s already holds a freeze (write-once). Use --check, or --out for a trial." % out)
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    rt, tc = gm.rtlib(), gm.trainer()
    import sklearn
    import xgboost
    man = {"created": dt.datetime.now().isoformat(timespec="seconds"),
           "readme_sha256": gm.sha256_file(HERE / "README.md"),
           "python": sys.executable, "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
           "numpy": np.__version__, "seeds": gm.SEEDS, "grid": gm.GRID, "areas": {}}
    all_ok = True
    planes = {}
    for area in gm.AREAS:
        log("\n===== %s =====" % area)
        jm = joblib_meta(area)
        recs, skipped, warns = gm.read_live(area)
        sept = gm.sept_manifest(area)
        arr = gm.stack_records(area, recs, sept)
        tmp = out / ("pool_%s.partial.npz" % area)
        np.savez_compressed(tmp, **arr)
        tmp.rename(out / ("pool_%s.npz" % area))
        P = gm.load_pool(area, freeze_dir=out)
        summ = summarize(area, P)
        gone = sorted(set(sept) - set(P["s_name"].tolist()))
        moved = sorted(n for n, i in zip(P["s_name"], range(len(P["s_name"])))
                       if n in sept and not P["s_in_sept"][i])
        for k, v in summ.items():
            log("  %-34s %s" % (k, v))
        log("  joblib: %s, %d sessions, T %.3f, %d columns" % (jm["mtime"], jm["n_sessions"],
                                                               jm["reject_threshold"], jm["n_features"]))
        log("  September manifest %s: %d sessions, %d no longer labelled here %s, %d with changed labels %s"
            % (gm.SEPT_POOL[area].parent.name + "/" + gm.SEPT_POOL[area].name, len(sept), len(gone), gone,
               len(moved), moved))
        if skipped or warns:
            log("  SKIPPED by the trainer's loader (%d): %s" % (len(skipped), skipped))
            for w in warns:
                log("    %s" % str(w).strip())
        ok, detail = gate(area, recs, jm, out, tc)
        if ok is None:
            log("  GATE: none (%s)" % detail["note"])
        else:
            log("  GATE %s" % ("PASSED" if ok else "FAILED"))
            for k, v in detail.items():
                log("    %-26s %s" % (k, v))
            all_ok = all_ok and ok
        for i, n in enumerate(P["s_name"]):
            planes.setdefault((area, str(P["s_plane"][i])), []).append(str(n))
        man["areas"][area] = {
            "summary": summ, "joblib": jm, "gate": {"passed": ok, "detail": detail},
            "skipped": skipped, "loader_warnings": [str(w).strip() for w in warns],
            "september_manifest": str(gm.SEPT_POOL[area]), "september_gone": gone,
            "september_changed": moved, "npz_sha256": gm.sha256_file(out / ("pool_%s.npz" % area)),
            "sessions": [{"name": str(P["s_name"][i]), "is_bootstrap": bool(P["s_is_bs"][i]),
                          "n_cand": int(P["s_n_cand"][i]), "n_pos": int(P["s_n_pos"][i]),
                          "animal": str(P["s_animal"][i]), "in_sept": bool(P["s_in_sept"][i]),
                          "labels_sha256": str(P["s_labels_sha"][i]),
                          "features_sha256": str(P["s_feat_sha"][i])}
                         for i in range(len(P["s_name"]))]}
    shared = {k: v for k, v in planes.items() if len(v) > 1}
    log("\nrecording planes shared by more than one session: %d" % len(shared))
    for (area, pl), names in sorted(shared.items()):
        log("  %-6s %s: %s" % (area, pl, names))
    man["shared_planes"] = [{"area": a, "plane": p, "sessions": n} for (a, p), n in sorted(shared.items())]
    man["gate_all_passed"] = bool(all_ok)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="ascii")
    log("\nwrote %s (README sha256 %s)" % (out / "manifest.json", man["readme_sha256"][:16]))
    log("REPRODUCTION GATE: %s" % ("PASSED" if all_ok else "FAILED -- do not score anything on this freeze"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
