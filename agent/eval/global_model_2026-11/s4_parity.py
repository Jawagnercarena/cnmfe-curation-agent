"""
s4_parity.py -- is s4_cnn.py wired to the same folds and corpus rows as the
UNCHANGED September trainer?

One cell: vCA1, sessions held out, seed 42, fold 0.
  1. ../algo_bakeoff_2026-09/bakeoff_tabular.py writes the control npz that
     train_cnn2.py needs (September protocol) into results/bakeoff_bridge/;
  2. ../algo_bakeoff_2026-09/train_cnn2.py --smoke trains that fold for 2 epochs
     on the NEW corpus (BAKEOFF_CORPUS_TAG_vCA1) and logs its row counts;
  3. this script counts the rows s4_cnn.py would use for the same fold (no
     training) and reconciles the two.

The protocols differ on purpose, so the counts are reconciled, not equal:
  test rows scored        must be identical (same fold, same corpus)
  September training rows = agent train rows with a CNN input + bootstrap rows of weight > 0
  s4_cnn training rows    = the same, minus the duplicate deletes (weight 0 since
                            2026-11-20), plus the untestable agent sessions
                            (training-only in the deployed fit)
  agent weight            identical (vCA1 override)

Both subprocesses write only under results/bakeoff_bridge/ (step 2 uses the GPU
for about a minute).  Usage (ACORN python): python s4_parity.py --tag gm1129
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

BRIDGE = gm.RESULTS / "bakeoff_bridge"
os.environ["BAKEOFF_RESULTS"] = str(BRIDGE)
sys.path.insert(0, str(gm.BAKEOFF))

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

AREA, SEED = "vCA1", 42


def run(cmd, env, logfile):
    with open(logfile, "w", encoding="ascii", errors="replace") as fh:
        r = subprocess.run(cmd, env=env, cwd=str(gm.BAKEOFF), stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(Path(logfile).read_text(encoding="ascii", errors="replace")[-2000:])
        raise SystemExit("FAILED: %s" % " ".join(cmd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["BAKEOFF_CORPUS_TAG_%s" % AREA] = a.tag
    py = sys.executable
    ctrl = BRIDGE / ("%s_session_xgb_deployed_t8.npz" % AREA)
    if not ctrl.exists():
        run([py, "-B", "bakeoff_tabular.py", "--area", AREA, "--grouping", "session", "--contenders",
             "xgb_deployed", "--threads", "8"], env, BRIDGE / "parity_control.log")
    smoke = BRIDGE / "r2" / ("smoke_fixed12+nbtrace_%s_session.json" % AREA)
    if not smoke.exists():
        run([py, "-B", "train_cnn2.py", "--variant", "fixed12+nbtrace", "--cells", "%s:session" % AREA,
             "--smoke", "--threads", "8"], env, BRIDGE / "parity_train_cnn2.log")
    js = json.loads(smoke.read_text())
    theirs = js["folds"][0]
    assert theirs["seed"] == SEED and theirs["fold"] == 0 and Path(js["corpus"]).name.endswith("_%s.h5" % a.tag), \
        "the smoke run did not use seed 42 fold 0 of the %s corpus: %s" % (a.tag, js["corpus"])

    import train_cnn2 as T2
    import s4_cnn
    X, tr, off, meta, parts = s4_cnn.load_all(T2, a.tag, str(T2.rt.DATA_PARENT))
    del X, tr
    P = gm.load_pool(AREA)
    crow, _n_miss, _n_exp = s4_cnn.row_map(P, parts[AREA])
    sp = gm.area_splits(P, "S", SEED)[0]
    rows, w, agw = gm.area_block(P, sp["ag"], sp["fx"])
    cr = crow[rows]
    has = cr >= 0
    is_bs, dup = P["is_bs_row"][rows], P["dup"][rows]
    n_ag_tr = len(sp["ag"])
    in_ag = np.arange(len(rows)) < n_ag_tr
    mine_train = int((has & (w > 0)).sum())
    n_agent_fold = int((has & in_ag).sum())                 # agent train rows with a CNN input, duplicates included
    n_dup = int((has & in_ag & dup).sum())
    n_rest = int((has & ~in_ag & ~is_bs & (w > 0)).sum())   # untestable agent sessions
    n_bs = int((has & is_bs & (w > 0)).sum())
    mine_test = int((crow[sp["te"]] >= 0).sum())
    rt = T2.rt
    y = P["y"][rows][has & (w > 0)]
    spw_mine = rt.spw_of(y, w[has & (w > 0)])
    print("cell: %s, sessions held out, seed %d, fold 0, corpus tag %s" % (AREA, SEED, a.tag))
    print("                           September trainer   s4_cnn")
    print("test rows scored           %-19d %d" % (theirs["n_test_scored"], mine_test))
    print("training rows              %-19d %d" % (theirs["n_train"], mine_train))
    print("agent weight               %-19.2f %.2f" % (theirs["agw"], agw))
    print("class weight               %-19.3f %.3f" % (theirs["spw"], spw_mine))
    print("s4_cnn components: agent train rows with a CNN input %d (of them duplicate deletes %d), "
          "untestable agent sessions %d, bootstrap rows of weight > 0 %d" % (n_agent_fold, n_dup, n_rest, n_bs))
    checks = [("test rows identical", theirs["n_test_scored"] == mine_test),
              ("September training rows = agent train rows + bootstrap rows", theirs["n_train"] == n_agent_fold + n_bs),
              ("s4_cnn training rows = September's - duplicates + untestable",
               mine_train == theirs["n_train"] - n_dup + n_rest),
              ("agent weight identical", abs(theirs["agw"] - agw) < 1e-12)]
    ok = True
    for name, good in checks:
        print(("  ok    " if good else "  FAIL  ") + name)
        ok = ok and good
    print("PARITY %s" % ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
