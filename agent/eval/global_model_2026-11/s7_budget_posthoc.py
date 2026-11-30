"""
s7_budget_posthoc.py -- POST HOC: junk caught at a fixed false auto-reject budget.

Not part of the pre-registration.  Requested by the user on 2026-11-30, after
every verdict was known (README, Amendment 2).  It changes no verdict and
gates nothing.

Why: the pre-registered G2 point compares junk caught at the control's own
false auto-reject at the area's deployed threshold.  On vCA1 that is 0.25%,
about 4 kept cells, so the comparison is very noisy.  The standing rule allows
a mean false auto-reject of 0.85%; this script compares the arms there.

Two readings, both per arm against T0 on the rows both score (reviewed rows,
duplicate deletes left out), both with the threshold chosen on the block
itself and re-chosen inside every session resample (so the interval carries
the uncertainty of the threshold choice):

  exact  per seed, the largest threshold on the fine grid (0.001 steps, the
         grid of the pre-registered matched point) whose false auto-reject is
         <= the budget; junk caught there; mean over seeds.
  rule   the standing rule as production applies it: ONE threshold for all
         seeds on the coarse grid (gm.GRID) with mean false auto-reject
         <= 0.85% and worst seed <= 1.0%; junk caught there, mean over seeds.

Where no threshold qualifies the arm auto-rejects nothing (threshold 0, junk 0).
The thresholds are in-sample for every arm: this measures what the ranking
allows at the budget, not whether a threshold chosen in advance keeps the
budget on new data (G1 is the test of that).

Reads results/freeze/ and results/scores/.  Writes BUDGET_POSTHOC.md beside
this file and results/tables/budget_posthoc.json (both into --out-dir if given).

Usage: python s7_budget_posthoc.py [--boot 1000] [--out-dir DIR]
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
import s5_eval as ev  # noqa: E402

BUDGET = 0.85                   # % of kept cells; the standing rule's mean limit
SENSITIVITY = (0.5, 1.0)        # exact reading only
RULE_MEAN, RULE_WORST = 0.85, 1.0
EPS = 1e-9
BOOT_SEED = 17                  # the seed s5_eval.py uses, so the resamples are the same sessions
VIEWS = ("S", "A")
BLOCKS = {"vCA1": ("fully_reviewed", "all", "censored"), "BLA": ("all", "fully_reviewed", "censored"),
          "DG_AL": ("fully_reviewed",)}


def at_budget(pr, W, budget):
    """Per resample and seed, (B, S): junk caught (%), false auto-reject (%) and the
    threshold at the largest fine-grid threshold whose false auto-reject is <= budget."""
    far, junk = ev.curves(pr, W, ev.MGRID)
    ok = far <= budget + EPS
    G = far.shape[-1]
    j = G - 1 - np.argmax(ok[..., ::-1], axis=-1)
    has = ok.any(axis=-1)
    jn = np.where(has, np.take_along_axis(junk, j[..., None], axis=-1)[..., 0], 0.0)
    fn = np.where(has, np.take_along_axis(far, j[..., None], axis=-1)[..., 0], 0.0)
    th = np.where(has, ev.MGRID[j], 0.0)
    return jn, fn, th


def at_rule(pr, W):
    """Per resample, (B,): junk caught (%), mean false auto-reject (%) and the
    threshold of the standing rule (gm.rule_T on gm.GRID), one threshold for all seeds."""
    ts = np.array(gm.GRID)
    far, junk = ev.curves(pr, W, ts)
    far_mean, junk_mean = far.mean(axis=1), junk.mean(axis=1)
    ok = (far_mean <= RULE_MEAN + EPS) & (far.max(axis=1) <= RULE_WORST + EPS)
    G = len(ts)
    j = G - 1 - np.argmax(ok[:, ::-1], axis=-1)
    has = ok.any(axis=-1)
    b = np.arange(len(far))
    return (np.where(has, junk_mean[b, j], 0.0), np.where(has, far_mean[b, j], 0.0), np.where(has, ts[j], 0.0))


def _interval(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [5, 95])
    return float(lo), float(hi)


def compare(c, arm):
    """Arm against T0 inside one Cell: the exact reading at every budget and the rule reading."""
    out = {"n_pos": c.n_pos, "n_junk": c.n_junk, "n_sessions": c.n_sessions, "n_seeds": c.n_seeds, "exact": {}}
    for budget in (BUDGET,) + SENSITIVITY:
        jr, fr, tr = at_budget(c.pr["T0"], c.W1, budget)
        jn, fn, tn = at_budget(c.pr[arm], c.W1, budget)
        d = jn[0] - jr[0]
        e = {"T0_junk": float(jr[0].mean()), "T0_far": float(fr[0].mean()), "T0_thr": float(tr[0].mean()),
             "junk": float(jn[0].mean()), "far": float(fn[0].mean()), "thr": float(tn[0].mean()),
             "thr_min": float(tn[0].min()), "thr_max": float(tn[0].max()),
             "d_junk": float(d.mean()), "d_junk_min": float(d.min()), "d_junk_n_pos": int((d > 0).sum())}
        if c.WB is not None:
            bjr = at_budget(c.pr["T0"], c.WB, budget)[0]
            bjn = at_budget(c.pr[arm], c.WB, budget)[0]
            e["d_junk_lo"], e["d_junk_hi"] = _interval(bjn.mean(axis=1) - bjr.mean(axis=1))
            e["n_boot"] = int(len(c.WB))
        out["exact"]["%.2f" % budget] = e
    jr, fr, tr = at_rule(c.pr["T0"], c.W1)
    jn, fn, tn = at_rule(c.pr[arm], c.W1)
    r = {"T0_junk": float(jr[0]), "T0_far": float(fr[0]), "T0_thr": float(tr[0]),
         "junk": float(jn[0]), "far": float(fn[0]), "thr": float(tn[0]), "d_junk": float(jn[0] - jr[0])}
    if c.WB is not None:
        bjr, _, btr = at_rule(c.pr["T0"], c.WB)
        bjn, _, btn = at_rule(c.pr[arm], c.WB)
        r["d_junk_lo"], r["d_junk_hi"] = _interval(bjn - bjr)
        r["T0_thr_lo"], r["T0_thr_hi"] = _interval(btr)
        r["thr_lo"], r["thr_hi"] = _interval(btn)
    out["rule"] = r
    return out


def evaluate(scores_dir, n_boot):
    man = gm.load_manifest()
    S = ev.Scores(scores_dir)
    R = {"created": dt.datetime.now().isoformat(timespec="seconds"), "n_boot": n_boot, "budget": BUDGET,
         "sensitivity": list(SENSITIVITY), "rule": [RULE_MEAN, RULE_WORST], "cells": {}, "crosscheck": []}
    ej = gm.RESULTS / "tables" / "eval.json"
    E = json.loads(ej.read_text(encoding="ascii"))["cells"] if ej.exists() else {}
    for area, blocks in BLOCKS.items():
        P = gm.load_pool(area)
        t_ref = ev.t_deployed(area, man)
        for view in VIEWS:
            t0 = S.get("T0", view, area)
            if t0 is None:
                continue
            for bname in blocks:
                rows = ev.blocks_of(P)[bname]
                key = "%s|%s|%s" % (area, view, bname)
                cell = {}
                for arm in ev.MAIN_ARMS[1:]:
                    s = S.get(arm, view, area)
                    if s is None:
                        continue
                    c = ev.Cell(P, {"T0": t0, arm: s}, rows, t_ref, n_boot, seed=BOOT_SEED)
                    if not c.ok:
                        continue
                    cell[arm] = compare(c, arm)
                    # the rule reading must reproduce the "rule T" column of s5_eval.py
                    for a, pre in ((arm, ""), ("T0", "T0_")):
                        ref = E.get(key, {}).get(a)
                        if ref is None or (a == "T0" and arm != ev.MAIN_ARMS[1]):
                            continue
                        r = cell[arm]["rule"]
                        same = ((ref.get("rule_T") is None and r[pre + "thr"] == 0.0) or
                                (ref.get("rule_T") is not None and abs(r[pre + "thr"] - ref["rule_T"]) < 1e-9
                                 and abs(r[pre + "far"] - ref["rule_far"]) < 1e-6
                                 and abs(r[pre + "junk"] - ref["rule_junk"]) < 1e-6))
                        R["crosscheck"].append({"cell": key, "arm": a, "same": bool(same)})
                if cell:
                    R["cells"][key] = cell
    return R


def f(x, nd=1):
    return "n/a" if x is None or not np.isfinite(x) else "%+.*f" % (nd, x)


def render(R):
    L = []
    w = L.append
    w("# Junk caught at a fixed false auto-reject budget -- POST HOC")
    w("")
    w("Generated %s by `s7_budget_posthoc.py`, %d session resamples. Not pre-registered: requested by the user on "
      "2026-11-30 after every verdict was known (`README.md`, Amendment 2). It changes no verdict."
      % (R["created"], R["n_boot"]))
    w("")
    w("Per arm against T0 on the rows both score (reviewed, duplicate deletes left out). 'exact' = per seed, the "
      "largest threshold in 0.001 steps whose false auto-reject on the block is at most the budget; junk caught "
      "there, mean over seeds. 'rule' = the standing rule as production applies it: one threshold for all seeds on "
      "the coarse grid with mean false auto-reject <= %.2f%% and worst seed <= %.1f%%. Thresholds are chosen on the "
      "block itself for every arm and re-chosen inside every resample. Brackets: 90%% session-bootstrap interval of "
      "the difference to T0; (n/N) = seeds with a positive difference." % (RULE_MEAN, RULE_WORST))
    w("")
    n_ok = sum(1 for x in R["crosscheck"] if x["same"])
    w("Cross-check: the rule reading reproduces the 'rule T' column of `RESULTS_TABLES.md` (threshold, false "
      "auto-reject, junk) in %d of %d arm x cell entries." % (n_ok, len(R["crosscheck"])))
    for key, cell in R["cells"].items():
        area, view, bname = key.split("|")
        any_arm = next(iter(cell.values()))
        w("")
        w("### %s, view %s, %s (%d sessions, %d kept, %d reviewed deletes)"
          % (area, view, bname, any_arm["n_sessions"], any_arm["n_pos"], any_arm["n_junk"]))
        w("")
        w("| arm | seeds | exact %.2f%%: threshold | junk caught | vs T0 [90%%] | rule: threshold | miss rate / junk | "
          "vs T0 [90%%] | exact %.1f%%: vs T0 [90%%] | exact %.1f%%: vs T0 [90%%] |"
          % (BUDGET, SENSITIVITY[0], SENSITIVITY[1]))
        w("|---|---|---|---|---|---|---|---|---|---|")
        e0, r0 = any_arm["exact"]["%.2f" % BUDGET], any_arm["rule"]
        w("| T0 | %d | %.3f | %.1f%% | - | %.3f | %.2f%% / %.1f%% | - | (%.1f%%) | (%.1f%%) |"
          % (any_arm["n_seeds"], e0["T0_thr"], e0["T0_junk"], r0["T0_thr"], r0["T0_far"], r0["T0_junk"],
             any_arm["exact"]["%.2f" % SENSITIVITY[0]]["T0_junk"], any_arm["exact"]["%.2f" % SENSITIVITY[1]]["T0_junk"]))
        for arm, a in cell.items():
            e, r = a["exact"]["%.2f" % BUDGET], a["rule"]
            cols = ["%s" % arm, "%d" % a["n_seeds"], "%.3f" % e["thr"], "%.1f%%" % e["junk"],
                    "%s [%s, %s] (%d/%d)" % (f(e["d_junk"]), f(e.get("d_junk_lo")), f(e.get("d_junk_hi")),
                                             e["d_junk_n_pos"], a["n_seeds"]),
                    "%.3f" % r["thr"], "%.2f%% / %.1f%%" % (r["far"], r["junk"]),
                    "%s [%s, %s]" % (f(r["d_junk"]), f(r.get("d_junk_lo")), f(r.get("d_junk_hi")))]
            for b in SENSITIVITY:
                s = a["exact"]["%.2f" % b]
                cols.append("%s [%s, %s] (%d/%d)" % (f(s["d_junk"]), f(s.get("d_junk_lo")), f(s.get("d_junk_hi")),
                                                     s["d_junk_n_pos"], a["n_seeds"]))
            w("| " + " | ".join(cols) + " |")
    w("")
    w("T0 row: its own numbers on the rows of the first arm listed; the last two columns give T0's junk caught at "
      "that budget in parentheses. 'vs T0' is in percentage points of reviewed deletes.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--scores-dir", default=str(gm.SCORES))
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    R = evaluate(a.scores_dir, a.boot)
    out_dir = Path(a.out_dir) if a.out_dir else None
    tab_dir = out_dir if out_dir else gm.RESULTS / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    (tab_dir / "budget_posthoc.json").write_text(json.dumps(R, indent=1, default=float), encoding="ascii")
    md = render(R)
    (out_dir / "BUDGET_POSTHOC.md" if out_dir else HERE / "BUDGET_POSTHOC.md").write_text(md, encoding="ascii")
    print(md)


if __name__ == "__main__":
    main()
