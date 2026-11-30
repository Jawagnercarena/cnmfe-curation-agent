"""
validate_vs_1111.py -- check agent/noise_flag.py against the 2026-11-11 table, and
tabulate its calls against the hand-set seeds.  Read-only on data; writes only
validate_vs_1111.json beside this file (the .txt is this script's stdout).

For every session of eval/3odor_intake_2026-11/redteam/c6_sessions.tsv (111):
  - noise_rel from noise_flag.measure() on the movie as it is today, against the
    cached 11-11 value (expected equal except for movies re-made since 11-11);
  - the flag at the vCA1 cut and the hand call:
      6odor: min_corr of the session's last "Final parameters" line in agent_run.log
             (the seed it actually ran at);
      3odor: the min_corr param_overrides.json gives it now (the seed it runs at);
             sessions in the stager's NOT_RUN are listed but not counted.

The 11-11 reference is the full-precision noise_rel in redteam/cache/<session>.npz
(the .tsv rounds to 4 decimals); the .tsv value is used only if a cache file is missing.

Usage: python validate_vs_1111.py [--reuse]
  --reuse  take the measurements from validate_vs_1111.json instead of re-reading
           the movies (same numbers; only the report is rebuilt).
"""
import ast
import csv
import numpy as np
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]
sys.path.insert(0, str(AGENT))
import config_vCA1 as cfg   # noqa: E402
import noise_flag as nf     # noqa: E402

TABLE = AGENT / "eval" / "3odor_intake_2026-11" / "redteam" / "c6_sessions.tsv"
CACHE = TABLE.parent / "cache"          # full-precision 11-11 values (the table rounds to 4 decimals)
DIR_3ODOR = Path("D:/2p data/3odor")
DIR_6ODOR = cfg.DATA_ROOT / "6odorDualDiffRew"
PREFIX = "AVG5x-TSeries-"
REMADE = {"093026-pnb102-600um-3z-000": "3odor re-registered 2026-11-22",
          "100926-pnb102-452um-3z-000": "3odor re-registered 2026-11-22",
          "090826-pnb104-425um-3z-000": "6odor re-registered 2026-11-21",
          "090826-pnb102-497um-3z-000": "6odor re-registered 2026-11-21"}


def stager_not_run():
    p = AGENT / "eval" / "cohort5_2026-09" / "stage_3odor_2026-11-21.py"
    spec = importlib.util.spec_from_file_location("stager", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return set(mod.NOT_RUN)


def ran_at(session_dir):
    log = session_dir / "agent_run.log"
    if not log.exists():
        return None
    last = None
    for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"Final parameters: (\{.*\})", ln)
        if m:
            last = ast.literal_eval(m.group(1)).get("min_corr")
    return last


def main():
    cut, dim_seed = float(cfg.NOISE_FLAG_CUT), float(cfg.NOISE_FLAG_DIM_SEED)
    not_run = stager_not_run()
    rows = list(csv.DictReader(open(TABLE, encoding="utf-8"), delimiter="\t"))
    prev = {}
    if "--reuse" in sys.argv:
        prev = {x["session"]: x for x in json.loads((HERE / "validate_vs_1111.json").read_text(encoding="utf-8"))}
    out = []
    print(f"cut {cut:.2f}, dim seed {dim_seed:.2f}; {len(rows)} sessions in {TABLE.name}")
    print(f"  {'session':30s} {'grp':5s} {'cached':>7s} {'now':>7s} {'diff':>8s}  {'flag':6s} {'seed':>6s} {'seed from':22s} call")
    for r in rows:
        name, grp = r["session"], r["group"]
        stem = PREFIX + name
        if grp == "3odor":
            tif = DIR_3ODOR / (stem + ".tif")
            seed, src = nf.override_seed(stem)
            src = "param_overrides " + src.split()[0] if seed is not None else "none"
        else:
            sd = DIR_6ODOR / stem
            tif = sd / (stem + ".tif")
            seed, src = ran_at(sd), "agent_run.log"
        cz = CACHE / (name + ".npz")
        cached = float(np.load(cz, allow_pickle=True)["noise_rel"]) if cz.exists() else float(r["noise_rel"])
        rec = {"session": name, "group": grp, "cached": cached, "cached_from": "cache npz" if cz.exists() else "tsv",
               "seed": seed, "seed_from": src, "not_run": stem in not_run, "remade": REMADE.get(name)}
        if name in prev:
            rec.update({k: prev[name][k] for k in ("now", "noise", "range_p1_p99", "layout_ok", "error")
                        if k in prev[name]})
        else:
            try:
                m = nf.measure(tif)
                rec.update(now=m["noise_rel"], noise=m["noise"], range_p1_p99=m["range_p1_p99"],
                           layout_ok=m["calibrated_layout"])
            except Exception as e:
                rec.update(now=None, error=f"{type(e).__name__}: {e}")
        rec["flag"] = nf.flag_of(rec["now"], cut)
        rec["agrees"] = None if rec["not_run"] else nf.agrees(rec["flag"], seed, dim_seed)
        out.append(rec)
        diff = "" if rec["now"] is None else f"{rec['now'] - rec['cached']:+.1e}"
        call = ("not run" if rec["not_run"] else
                {True: "agrees", False: "DISAGREES", None: "-"}[rec["agrees"]])
        note = (" [" + rec["remade"] + "]") if rec["remade"] else ""
        note += (" ERROR " + rec["error"]) if "error" in rec else ""
        now = "" if rec["now"] is None else f"{rec['now']:.4f}"
        print(f"  {name:30s} {grp:5s} {rec['cached']:7.4f} {now:>7s} {diff:>8s}  {rec['flag']:6s} "
              f"{str(seed):>6s} {src:22s} {call}{note}")

    print()
    ok = [x for x in out if x["now"] is not None]
    same = [x for x in ok if abs(x["now"] - x["cached"]) < 1e-9]
    moved = [x for x in ok if abs(x["now"] - x["cached"]) >= 1e-9]
    print(f"REPRODUCTION: measured {len(ok)} of {len(out)} (reference: {sum(x['cached_from'] == 'cache npz' for x in out)} "
          f"cache npz, {sum(x['cached_from'] == 'tsv' for x in out)} tsv); equal to the 11-11 value (|diff| < 1e-9): "
          f"{len(same)}; different: {len(moved)}")
    if same:
        print(f"  largest |diff| among the equal ones: {max(abs(x['now'] - x['cached']) for x in same):.2e}")
    for x in moved:
        print(f"  {x['session']}: {x['cached']:.4f} -> {x['now']:.4f}  ({x['remade'] or 'NOT a known re-make'})")
    for x in out:
        if x["now"] is None:
            print(f"  not measured: {x['session']}: {x.get('error')}")
    for grp in ("6odor", "3odor"):
        sub = [x for x in out if x["group"] == grp and not x["not_run"] and x["agrees"] is not None]
        dis = [x for x in sub if x["agrees"] is False]
        print(f"CALLS {grp}: {len(sub)} comparable, agree {len(sub) - len(dis)}, disagree {len(dis)}"
              + ("" if grp == "6odor" else f" (not run, not counted: {sum(x['not_run'] for x in out if x['group'] == grp)})"))
        for x in dis:
            print(f"  DISAGREES {x['session']}: noise_rel {x['now']:.4f} flag {x['flag']}, seed {x['seed']} ({x['seed_from']})")
    (HERE / "validate_vs_1111.json").write_text(json.dumps(out, indent=1), encoding="ascii")
    print("\nwrote validate_vs_1111.json")


if __name__ == "__main__":
    main()
