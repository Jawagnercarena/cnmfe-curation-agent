"""
s1_crosscheck.py -- independent check of gm_lib's fold loop under pinned
threads and of view A (animals held out).

The 2026-11-27 threshold harness (cohort5_2026-09/analysis_2026-11-27/
threshold/threshold_oof_deployed.npz) scored the vCA1 pool of that day (224
sessions) with its own loop, 8 seeds, 8 threads, session- and animal-grouped.
Here the frozen pool is cut back to the sessions of that harness's pool (every
frozen vCA1 session except those ingested after 2026-11-27) and gm_lib.run_area
is run on it.  Expected: identical scores in both groupings.

Read-only; prints, writes nothing.

Usage: python s1_crosscheck.py [--seeds 8]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "8"

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

REF = (gm.AGENT / "eval" / "cohort5_2026-09" / "analysis_2026-11-27" / "threshold"
       / "threshold_oof_deployed.npz")
CUTOFF = "2026-11-28"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()
    with np.load(REF, allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files}
    full = gm.load_pool("vCA1")
    keep = np.array([not (str(i) >= CUTOFF) for i in full["s_ingested"]])
    dropped = full["s_name"][~keep].tolist()
    P = gm.load_pool("vCA1", keep=keep)
    print("frozen vCA1 sessions %d; ingested on or after %s and left out: %s"
          % (len(full["s_name"]), CUTOFF, dropped))
    names = P["s_name"][P["cv_s"]]
    print("testable sessions here %d, in the reference %d; same names in the same order: %s"
          % (len(names), len(ref["names"]), bool(len(names) == len(ref["names"])
                                                 and (names == ref["names"]).all())))
    same_rows = (len(P["y_cv"]) == len(ref["y"]) and (P["y_cv"] == ref["y"]).all()
                 and (P["rev_cv"] == ref["reviewed"]).all() and (P["dup_cv"] == ref["duplicate"]).all()
                 and (P["g"] == ref["g"]).all() and (P["an_cv"] == ref["animals"]).all())
    print("rows, labels, reviewed, duplicate, session and animal arrays identical: %s" % bool(same_rows))
    if not same_rows:
        print("CROSS-CHECK NOT POSSIBLE: the pools differ")
        sys.exit(1)
    seeds = [int(s) for s in ref["seeds"][:a.seeds]]
    assert seeds == gm.SEEDS[:len(seeds)]
    ok = True
    for view, key in (("S", "oof_session"), ("A", "oof_animal")):
        worst = 0.0
        for i, s in enumerate(seeds):
            mine = gm.run_area(P, view, s, n_jobs=8)
            worst = max(worst, float(np.nanmax(np.abs(mine - ref[key][i]))))
        print("view %s (%s), %d seeds: max |score difference| = %.3g" % (view, key, len(seeds), worst))
        ok = ok and worst == 0.0
    print("CROSS-CHECK %s" % ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
