"""
s1_tabular.py -- every tabular arm of the README on the frozen pool.

Reads results/freeze/ only (no data-root access).  Writes
results/scores/<arm>__<view>.npz + .json; an existing file is never
overwritten (the job is skipped), so the script is resumable.

Arms (README, Arms / side lanes):
  T0      per-area deployed protocol (the control)          views S A P Ssept Asept
  T0aa    T0 with another model seed (A/A noise floor)      views S A
  T1      one fit on all areas, 35 columns                  views S A P X Ssept Asept
  T0c13 / T1c13   the same two on the 13 base columns       views S A (+X for T1c13)
  T0nb  / T1nb    the same two without nb_corr_max          views S A
Ssept / Asept = views S / A on the September pool alone (the training side of
view P); they give the threshold of rule G1 (ii).

xgboost threads pinned (default 8): OMP env before numpy + n_jobs.

Usage: python s1_tabular.py [--seeds 8] [--threads 8] [--only T0,T1] [--scores-dir DIR]
"""
import os
import sys


def _early_threads(default=8):
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if a.startswith("--threads="):
            return int(a.split("=", 1)[1])
    return default


THREADS = _early_threads()
if THREADS > 0:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = str(THREADS)
N_JOBS = THREADS if THREADS > 0 else -1

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

NB_COL = 13 + 13 + 5          # nb_corr_max: base 13 | ranks 13 | v2b[5]
AA_MODEL_SEED = 43


def log(msg=""):
    print("[%s] %s" % (dt.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def cols_for(lane, P):
    """Column selection of a lane for a per-area fit, or 'skip'."""
    if lane == "full":
        return None
    if lane == "c13":
        return None if P["width"] == 13 else np.arange(13)
    if lane == "nb":
        return "skip" if P["width"] != 35 else np.array([c for c in range(35) if c != NB_COL])
    raise ValueError(lane)


def per_area(pools, view, seeds, lane="full", aa=False):
    out = {}
    for a, P in pools.items():
        cols = cols_for(lane, P)
        if isinstance(cols, str):
            continue
        if view == "P" and not (~P["in_sept_row"][P["cv"]]).any():
            continue
        rows = []
        for s in seeds:
            ms = None
            if aa:
                ms = (s + 1000) if gm.fixed_split(P, view) else AA_MODEL_SEED
            rows.append(gm.run_area(P, view, s, N_JOBS, cols=cols, model_seed=ms))
        out[a] = np.array(rows)
    return out


def global_(pools, view, seeds, lane="full"):
    cols = {"full": None, "c13": np.arange(13),
            "nb": np.array([c for c in range(35) if c != NB_COL])}[lane]
    runs = [gm.run_global(pools, view, s, N_JOBS, cols=cols, key="X35") for s in seeds]
    out = {a: np.array([r[a] for r in runs]) for a in pools}
    return {a: v for a, v in out.items() if not np.isnan(v).all()}


def to_full(sub_scores, sub, full):
    """Scores of a sub-pool laid out on the full pool's testable rows."""
    out = {}
    for a, v in sub_scores.items():
        pos = np.searchsorted(full[a]["cv"], sub[a]["cv"])
        assert (full[a]["cv"][pos] == sub[a]["cv"]).all()
        o = np.full((v.shape[0], len(full[a]["cv"])), np.nan)
        o[:, pos] = v
        out[a] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only", default="", help="comma list of arms")
    ap.add_argument("--scores-dir", default=str(gm.SCORES))
    a = ap.parse_args()
    seeds = gm.SEEDS[:a.seeds]
    only = set(x for x in a.only.split(",") if x)
    sdir = Path(a.scores_dir)
    man = gm.load_manifest()
    if not man.get("gate_all_passed"):
        log("REFUSED: the freeze did not pass the reproduction gate")
        sys.exit(2)
    import xgboost
    full = {ar: gm.load_pool(ar) for ar in gm.AREAS}
    sept = {ar: gm.load_pool(ar, keep=full[ar]["s_in_sept"]) for ar in gm.AREAS}
    for ar in gm.AREAS:
        log("%-6s full pool: %d testable sessions / %d rows; September pool: %d testable / %d rows"
            % (ar, len(full[ar]["cv_s"]), len(full[ar]["cv"]), len(sept[ar]["cv_s"]), len(sept[ar]["cv"])))
    log("seeds %s; xgboost %s; threads %d (n_jobs %d)" % (seeds, xgboost.__version__, THREADS, N_JOBS))

    jobs = [
        ("T0aa", "S", lambda: per_area(full, "S", seeds, aa=True)),
        ("T0aa", "A", lambda: per_area(full, "A", seeds, aa=True)),
        ("T0", "S", lambda: per_area(full, "S", seeds)),
        ("T0", "A", lambda: per_area(full, "A", seeds)),
        ("T0", "P", lambda: per_area(full, "P", seeds)),
        ("T0", "Ssept", lambda: to_full(per_area(sept, "S", seeds), sept, full)),
        ("T0", "Asept", lambda: to_full(per_area(sept, "A", seeds), sept, full)),
        ("T1", "S", lambda: global_(full, "S", seeds)),
        ("T1", "A", lambda: global_(full, "A", seeds)),
        ("T1", "P", lambda: global_(full, "P", seeds)),
        ("T1", "X", lambda: global_(full, "X", seeds)),
        ("T1", "Ssept", lambda: to_full(global_(sept, "S", seeds), sept, full)),
        ("T1", "Asept", lambda: to_full(global_(sept, "A", seeds), sept, full)),
        ("T0c13", "S", lambda: per_area(full, "S", seeds, lane="c13")),
        ("T0c13", "A", lambda: per_area(full, "A", seeds, lane="c13")),
        ("T1c13", "S", lambda: global_(full, "S", seeds, lane="c13")),
        ("T1c13", "A", lambda: global_(full, "A", seeds, lane="c13")),
        ("T1c13", "X", lambda: global_(full, "X", seeds, lane="c13")),
        ("T0nb", "S", lambda: per_area(full, "S", seeds, lane="nb")),
        ("T0nb", "A", lambda: per_area(full, "A", seeds, lane="nb")),
        ("T1nb", "S", lambda: global_(full, "S", seeds, lane="nb")),
        ("T1nb", "A", lambda: global_(full, "A", seeds, lane="nb")),
    ]
    t_all = time.time()
    for arm, view, fn in jobs:
        if only and arm not in only:
            continue
        p = gm.score_path(arm, view, sdir)
        if p.exists():
            log("%-6s %-6s exists, skipped (%s)" % (arm, view, p.name))
            continue
        t0 = time.time()
        res = fn()
        meta = {"arm": arm, "view": view, "seeds": seeds, "threads": THREADS, "n_jobs": N_JOBS,
                "xgboost": xgboost.__version__, "python": sys.executable,
                "readme_sha256": man["readme_sha256"], "freeze_created": man["created"],
                "seconds": round(time.time() - t0, 1),
                "scored_rows": {ar: int((~np.isnan(v).any(axis=0)).sum()) for ar, v in res.items()},
                "written": dt.datetime.now().isoformat(timespec="seconds")}
        gm.save_scores(arm, view, res, seeds, meta, sdir)
        log("%-6s %-6s %6.1f s  scored rows %s" % (arm, view, meta["seconds"], meta["scored_rows"]))
    log("done, %.1f min" % ((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()
