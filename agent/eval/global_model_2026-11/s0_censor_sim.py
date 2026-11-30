"""
s0_censor_sim.py -- how much does "reviewed AUC" flatter a blend when the rows a
tabular model auto-rejected were never reviewed?

A curating model removes its lowest-scored candidates before review, so the
reviewed rows are range-restricted on a tabular score.  Simulation: on rows that
WERE reviewed, drop the fraction q with the lowest score of a stand-in curating
model (the control of ANOTHER seed, i.e. a tabular model as correlated with the
control as a tabular model can be -- an upper bound on the effect), then
recompute blend AUC - control AUC on what is left.

Part 1 (always): the saved September-19 vCA1 scores of ../algo_bakeoff_2026-09
(control xgb_deployed, CNN fixed12+nbtrace, 8 seeds, both groupings); this
reproduces the planning-time figures quoted in README.md.
Part 2 (when results/scores/ holds C0): this experiment's fully reviewed
sessions, views S and A, per area.

Read-only on everything but results/censor_sim.txt (rewritten on every run).

Usage: python s0_censor_sim.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

QS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
S19 = gm.BAKEOFF / "results_0919"


def sim(ctrl, cnn, y, m, qs=QS):
    """ctrl, cnn: (seeds, rows); m: rows to use.  Returns {q: (blend gain, cnn gain, rows kept)}."""
    n = min(len(ctrl), len(cnn))
    out = {}
    for q in qs:
        gb, gc, nk = [], [], []
        for i in range(n):
            cur = ctrl[(i + 1) % n]
            idx = np.where(m)[0]
            if q > 0:
                cut = np.quantile(cur[idx], q)
                idx = idx[cur[idx] >= cut]
            if len(np.unique(y[idx])) < 2:
                continue
            a0 = roc_auc_score(y[idx], ctrl[i][idx])
            gb.append(roc_auc_score(y[idx], 0.5 * ctrl[i][idx] + 0.5 * cnn[i][idx]) - a0)
            gc.append(roc_auc_score(y[idx], cnn[i][idx]) - a0)
            nk.append(len(idx))
        out[q] = (float(np.mean(gb)), float(np.mean(gc)), int(np.mean(nk)))
    return out


def show(title, res, lines):
    lines.append(title)
    lines.append("  %-9s %-12s %-12s %s" % ("censored", "blend - T", "CNN - T", "rows left"))
    for q, (gb, gc, nk) in res.items():
        lines.append("  %-9s %+.4f      %+.4f      %d" % ("%d%%" % round(100 * q), gb, gc, nk))
    lines.append("")


def main():
    lines = ["Censoring simulation (s0_censor_sim.py); stand-in curating model = the control of another seed",
             "(an upper bound: a real curating model was an earlier, less similar model).", ""]
    for grp in ("session", "animal"):
        with np.load(S19 / ("vCA1_%s_xgb_deployed_t8.npz" % grp), allow_pickle=True) as z:
            ctrl, y, rev = z["oof"], z["y"].astype(int), z["reviewed"].astype(bool)
        with np.load(S19 / "r2" / ("fixed12+nbtrace_vCA1_%s.npz" % grp), allow_pickle=True) as z:
            cnn = z["oof"]
        m = rev & ~np.isnan(cnn).any(axis=0) & ~np.isnan(ctrl).any(axis=0)
        show("September-19 vCA1 pool, %s-grouped: %d rows, %d reviewed with a CNN score (%.1f%% of all rows)"
             % (grp, len(y), int(m.sum()), 100.0 * m.mean()), sim(ctrl, cnn, y, m), lines)
    for arm_t, arm_c in (("T0", "C0"), ("T1", "C1")):
        for view in ("S", "A"):
            if not (gm.score_path(arm_t, view).exists() and gm.score_path(arm_c, view).exists()):
                continue
            zt, zc = gm.load_scores(arm_t, view), gm.load_scores(arm_c, view)
            for area in gm.AREAS:
                if area not in zt or area not in zc:
                    continue
                P = gm.load_pool(area)
                m = (~P["censored_cv"] & ~P["dup_cv"] & ~np.isnan(zc[area]).any(axis=0)
                     & ~np.isnan(zt[area]).any(axis=0))
                if m.sum() < 200:
                    continue
                show("this experiment, %s fully reviewed sessions, view %s, %s vs %s: %d rows, %d kept"
                     % (area, view, arm_c, arm_t, int(m.sum()), int(P["y_cv"][m].sum())),
                     sim(zt[area], zc[area], P["y_cv"], m), lines)
    txt = "\n".join(lines) + "\n"
    (gm.RESULTS / "censor_sim.txt").write_text(txt, encoding="ascii")
    print(txt)


if __name__ == "__main__":
    main()
