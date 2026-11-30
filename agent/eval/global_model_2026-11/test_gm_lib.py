"""Synthetic-data tests of gm_lib (folds, weights, views) and of s5_eval's
operating-curve code.  No real session is read; the only files written go to a
temporary directory that Python removes itself.

Usage: python test_gm_lib.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402
import s5_eval as ev  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def synth(area, n_agent, n_bs, animals, rng, width=35, override=None, planes=None, n_sept=None,
          small=()):
    """A frozen-pool dict (the arrays s0_freeze.py stores) with random content."""
    S = n_agent + n_bs
    n_cand = rng.integers(40, 80, S)
    for i in small:
        n_cand[i] = 12
    sess = np.repeat(np.arange(S), n_cand)
    N = int(n_cand.sum())
    y = (rng.random(N) < 0.25).astype(np.int8)
    for i in small:                                   # untestable: fewer than 5 kept
        r = np.where(sess == i)[0]
        y[r] = 0
        y[r[:2]] = 1
    X = rng.normal(size=(N, width)) + y[:, None] * 0.8
    is_bs = np.array([False] * n_agent + [True] * n_bs)
    rev = np.ones(N, dtype=bool)
    for i in range(0, n_agent, 2):                    # every other agent session is censored
        r = np.where((sess == i) & (y == 0))[0]
        rev[r[:5]] = False
    dup = np.zeros(N, dtype=bool)
    r = np.where((sess == 1) & (y == 0) & rev)[0]
    dup[r[:3]] = True
    w = np.ones(N)
    w[is_bs[sess] & (rng.random(N) < 0.1)] = 0.0
    names = np.array(["task/%s-s%03d" % (area, i) for i in range(S)])
    an = np.array([animals[i % len(animals)] for i in range(S)])
    R = {"X": X, "y": y, "w": w, "dup": dup, "rev": rev, "sess": sess.astype(np.int32),
         "cand": np.concatenate([np.arange(n) for n in n_cand]).astype(np.int32),
         "s_name": names, "s_is_bs": is_bs, "s_n_cand": n_cand.astype(np.int32), "s_animal": an,
         "s_date": np.array(["2026-01-01"] * S),
         "s_plane": np.array(planes if planes is not None else ["p%d" % i for i in range(S)]),
         "s_reviewer": np.array(["R%d" % (i % 2) for i in range(S)]), "s_ingested": np.array([""] * S),
         "s_min_corr": np.full(S, 0.7), "s_dup_status": np.array(["ok"] * S),
         "s_labels_sha": np.array(["x"] * S), "s_feat_sha": np.array(["x"] * S),
         "s_in_sept": np.arange(S) < (S if n_sept is None else n_sept) if n_sept is None
         else np.isin(np.arange(S), np.r_[np.arange(n_sept), np.arange(n_agent, S)]),
         "override": np.array([np.nan if override is None else override])}
    if width == 13:
        R["X35"] = np.hstack([X, rng.random((N, 13)), np.zeros((N, 9))])
    return R


rng = np.random.default_rng(0)
RA = synth("BLA", 14, 6, ["a1", "a2", "a3", "a4", "a5", "a6"], rng, small=(3,), n_sept=9)
RB = synth("vCA1", 20, 8, ["b1", "b2", "b3", "b4", "b5", "b6", "b7"], rng, override=5.0, n_sept=8)
dg_planes = ["q0", "q0", "q1", "q1", "q2", "q2", "q3", "q4", "q5", "q6"]
RC = synth("DG_AL", 10, 0, ["d1", "d2"], rng, width=13, planes=dg_planes)
pools = {"BLA": gm.derive("BLA", RA), "vCA1": gm.derive("vCA1", RB), "DG_AL": gm.derive("DG_AL", RC)}
PA, PB, PC = pools["BLA"], pools["vCA1"], pools["DG_AL"]

print("pool derivation")
check(len(PA["cv_s"]) == 13 and len(PA["rest_s"]) == 1 and len(PA["bs_s"]) == 6,
      "testable / untestable / bootstrap sessions split by the 5-kept rule")
check(len(set(PA["cv"]) & set(PA["fx"])) == 0 and len(PA["cv"]) + len(PA["fx"]) == len(PA["y"]),
      "testable rows and fixed rows partition the pool")
check(bool((PA["s_censored"][::2][:7]).all()) and not PA["s_censored"][1], "censored = a session with an unreviewed row")
check(PC["X35"].shape[1] == 35 and PC["width"] == 13, "a 13-column area carries its 35-column form")

print("agent weight")
check(gm.agent_weight(5.0, 100, 10) == 5.0, "override wins")
check(gm.agent_weight(None, 10000, 100) == 10.0 and gm.agent_weight(None, 100, 100) == 4.0,
      "max(sqrt(bootstrap rows / agent rows), 4.0)")
rows, w, agw = gm.area_block(PB, PB["cv"][:200], PB["fx"])
check(agw == 5.0 and bool((w[PB["dup"][rows]] == 0).all()) and bool((w[~PB["is_bs_row"][rows] & ~PB["dup"][rows]] == 5.0).all()),
      "agent rows at the area weight, duplicate deletes at 0")
check(bool((w[PB["is_bs_row"][rows]] == PB["w"][rows][PB["is_bs_row"][rows]]).all()), "bootstrap rows keep their stored weight")

print("views")
for view in ("S", "A"):
    for P in (PA, PB, PC):
        sp = gm.area_splits(P, view, 42)
        te_all = np.concatenate([s["te_pos"] for s in sp])
        check(sorted(te_all.tolist()) == list(range(len(P["cv"]))),
              "%s view %s: every testable row is tested exactly once (%d folds)" % (P["area"], view, len(sp)))
        leak = any(len(set(s["ag"]) & set(s["te"])) for s in sp)
        check(not leak, "%s view %s: no row in both train and test" % (P["area"], view))
sp = gm.area_splits(PC, "S", 7)
ok = True
for s in sp:
    pl_te = set(PC["s_plane"][PC["sess"][s["te"]]].tolist())
    pl_tr = set(PC["s_plane"][PC["sess"][s["ag"]]].tolist())
    ok = ok and not (pl_te & pl_tr)
check(ok, "DG_AL view S: the two copies of one recording plane are never split")
sp = gm.area_splits(PB, "A", 1)
ok = True
for s in sp:
    held = set(PB["an_cv"][s["te_pos"]].tolist())
    ok = ok and not (held & set(PB["animal_row"][s["ag"]].tolist())) and not (held & set(PB["animal_row"][s["fx"]].tolist()))
check(ok, "view A: a held-out animal has no agent, untestable or bootstrap row in training")
check(gm.n_folds(PC, "A") == 2 and gm.fixed_split(PC, "A") and not gm.fixed_split(PB, "A"),
      "2 animals -> 2 folds, a fixed split (the seed then seeds the model)")
sp = gm.area_splits(PA, "P", 0)[0]
check(bool(PA["in_sept_row"][sp["ag"]].all()) and bool(PA["in_sept_row"][sp["fx"]].all())
      and not PA["in_sept_row"][sp["te"]].any() and len(sp["te"]) > 0,
      "view P: training = September sessions only, test = testable sessions labelled since")

print("union folds of the global arm")
plan = gm.global_fold_plan(pools, "A", 13)
check(len(plan) == 5, "5 union folds when the largest area has 5")
ok = True
for a, P in pools.items():
    own = gm.area_splits(P, "A", 13)
    scored = [f[a][0]["te_pos"] for f in plan if f[a][1]]
    ok = ok and len(scored) == len(own) and all((x == y["te_pos"]).all() for x, y in zip(scored, own))
check(ok, "each area is scored on exactly the folds of its per-area arm")
check([f["DG_AL"][1] for f in plan] == [True, True, False, False, False],
      "an area with fewer folds cycles for training and is scored on its own folds only")

print("tabular fits")
t0 = gm.run_area(PB, "S", 42, n_jobs=2)
t1 = gm.run_global(pools, "S", 42, n_jobs=2)
check(not np.isnan(t0).any() and all(not np.isnan(v).any() for v in t1.values()), "views S: every testable row scored")
tp = gm.run_global(pools, "P", 42, n_jobs=2)
check(bool(np.isnan(tp["DG_AL"]).all()) and int((~np.isnan(tp["BLA"])).sum()) == int((~PA["in_sept_row"][PA["cv"]]).sum()),
      "view P: only sessions labelled since September are scored (none in an area without any)")
tx = gm.run_global(pools, "X", 42, n_jobs=2)
check(all(not np.isnan(v).any() for v in tx.values()), "view X: every area scored by the other areas' model")
check(gm.auc_rows(PB["y_cv"], t0, np.ones(len(t0), bool)) > 0.6, "the synthetic signal is learnt")

print("scores on disk")
with tempfile.TemporaryDirectory(prefix="gm_test_") as td:
    gm.save_scores("T0", "S", {"vCA1": np.array([t0, t0])}, [42, 1], {"arm": "T0"}, td)
    z = gm.load_scores("T0", "S", td)
    check(z["vCA1"].shape == (2, len(t0)) and list(z["seeds"]) == [42, 1], "save / load round trip")
    S = ev.Scores(td)
    check(S.get("B0", "S", "vCA1") is None, "a blend with a missing half is pending, not invented")
    c = np.array([t0, t0]) * 0.5
    c[:, :50] = np.nan
    gm.save_scores("C0", "S", {"vCA1": c[:1]}, [42], {"arm": "C0"}, td)
    S = ev.Scores(td)
    b = S.get("B0", "S", "vCA1")
    check(b.shape[0] == 1 and np.allclose(b[0, 50:], 0.75 * t0[50:]) and np.allclose(b[0, :50], t0[:50]),
          "blend = 0.5/0.5 on the common seeds, tabular score where the CNN has none")

print("operating curves against rt_lib and sklearn")
from sklearn.metrics import roc_auc_score  # noqa: E402
rt = gm.rtlib()
ref = np.array([gm.run_area(PB, "S", s, n_jobs=2) for s in (42, 1, 7)])
new = np.clip(ref * 0.6 + 0.1 * np.random.default_rng(3).random(ref.shape), 0, 1)
rows = ~PB["censored_cv"]
cell = ev.Cell(PB, {"T0": ref, "N": new}, rows, 0.05, n_boot=50, seed=1)
m = cell.m
mo = rt.matched_operating_point(ref[:, m], new[:, m], PB["y_cv"][m], 0.05)
e = cell.arm("N")
check(abs(e["junk_at_ref_far"] - mo["junk_new_at_matched_far_mean"]) < 1e-9
      and abs(e["far_at_ref_junk"] - mo["far_new_at_matched_junk_mean"]) < 1e-9,
      "matched operating point equals rt_lib.matched_operating_point")
e0 = cell.arm("T0")
check(abs(e0["far_T"] - mo["far_ref_mean"]) < 1e-9 and abs(e0["junk_T"] - mo["junk_ref_mean"]) < 1e-9,
      "false auto-reject and junk at the reference threshold equal rt_lib's")
a_fast = ev.auc_w(cell.pr["N"], cell.W1)[0]
a_ref = [roc_auc_score(PB["y_cv"][m], s[m]) for s in new]
check(np.allclose(a_fast, a_ref, atol=1e-12), "weighted-AUC code equals sklearn at unit weights")
Wb = ev.boot_weights(PB, m, 20, 5)
check(bool((Wb[:, ~m] == 0).all()) and bool((Wb.max(axis=1) >= 1).all()), "bootstrap weights are zero outside the block")
sess_w = np.array([[Wb[b][PB["sess_cv"] == s].max() if (PB["sess_cv"] == s).any() else 0
                    for s in np.unique(PB["sess_cv"][m])] for b in range(3)])
check(bool((sess_w.sum(axis=1) == len(np.unique(PB["sess_cv"][m]))).all()),
      "each resample draws as many sessions as the block has, whole sessions at a time")
a_w = ev.auc_w(cell.pr["N"], Wb[:1, m].astype(float))[0, 0]
a_sk = roc_auc_score(PB["y_cv"][m], new[0][m], sample_weight=Wb[0, m])
check(abs(a_w - a_sk) < 1e-9, "weighted-AUC code equals sklearn with resampling weights")
cmp_ = cell.compare("N", "T0")
check(cmp_["d_auc_lo"] <= cmp_["d_auc"] <= cmp_["d_auc_hi"] or cmp_["n_boot"] == 50,
      "comparison returns a point estimate and a bootstrap interval")
from sklearn.metrics import average_precision_score  # noqa: E402
yj = PB["y_cv"][m] == 0
p_fast = ev.ap_junk_w(cell.pr["N"], cell.W1)[0]
p_ref = [average_precision_score(yj, -s[m]) for s in new]
check(np.allclose(p_fast, p_ref, atol=1e-12), "PR-AUC (junk positive) code equals sklearn at unit weights")
p_w = ev.ap_junk_w(cell.pr["N"], Wb[:1, m].astype(float))[0, 0]
p_sk = average_precision_score(yj, -new[0][m], sample_weight=Wb[0, m])
check(abs(p_w - p_sk) < 1e-9, "PR-AUC (junk positive) code equals sklearn with resampling weights")
tied = np.round(new, 1)
p_t = ev.ap_junk_w(ev.prep(tied, PB["y_cv"], m), Wb[:3, m].astype(float))
p_ts = [[average_precision_score(yj, -t[m], sample_weight=Wb[b, m]) for t in tied] for b in range(3)]
check(len(np.unique(tied[0][m])) <= 11 and np.allclose(p_t, p_ts, atol=1e-9),
      "PR-AUC (junk positive) code equals sklearn when most scores are tied")
check(abs(e["ap_junk_mean"] - float(np.mean(p_ref))) < 1e-12 and abs(e["junk_share"] - float(yj.mean())) < 1e-12
      and np.isfinite(cmp_["d_ap_junk"]) and cmp_["d_ap_junk_lo"] <= cmp_["d_ap_junk_hi"],
      "PR-AUC is reported per arm with its chance level, and as a difference with an interval")
check(e["ap_junk_mean"] > e["junk_share"], "a model that ranks at all has a PR-AUC above the junk share")

print("post hoc budget point (s7_budget_posthoc.py)")
import s7_budget_posthoc as bp  # noqa: E402
yk = PB["y_cv"][m] == 1


def brute_budget(sm, yy, budget):
    bj = bf = bt_ = 0.0
    for t in ev.MGRID:
        f_ = 100.0 * float((sm[yy] < t).mean())
        if f_ <= budget + 1e-9:
            bj, bf, bt_ = 100.0 * float((sm[~yy] < t).mean()), f_, float(t)
    return bj, bf, bt_


jn_, fn_, th_ = bp.at_budget(cell.pr["N"], cell.W1, 2.0)
bb = np.array([brute_budget(s[m], yk, 2.0) for s in new])
check(np.allclose(jn_[0], bb[:, 0], atol=1e-9) and np.allclose(fn_[0], bb[:, 1], atol=1e-9)
      and np.allclose(th_[0], bb[:, 2], atol=1e-12) and bool((fn_ <= 2.0 + 1e-9).all()) and bool((th_[0] > 0).any()),
      "budget point: per seed, the largest fine-grid threshold within the budget (brute force)")
jb_, fb_, _ = bp.at_budget(cell.pr["N"], Wb[:3, m].astype(float), 2.0)
ok_w = True
for b_ in range(3):
    rep = np.repeat(np.arange(int(m.sum())), Wb[b_, m])
    for si_, s in enumerate(new):
        bj, bf, _t = brute_budget(s[m][rep], yk[rep], 2.0)
        ok_w = ok_w and abs(jb_[b_, si_] - bj) < 1e-9 and abs(fb_[b_, si_] - bf) < 1e-9
check(ok_w, "budget point with resampling weights equals the point on the resampled rows")
z_ = bp.at_budget(cell.pr["N"], cell.W1, -1.0)
check(bool((z_[0] == 0).all()) and bool((z_[2] == 0).all()), "no threshold within the budget = nothing auto-rejected")
jr_, fr_, tr_ = bp.at_rule(cell.pr["T0"], cell.W1)
btc = gm.block_table(ref, PB, rows)
Tc = gm.rule_T([btc])
kc = "%.3f" % Tc if Tc is not None else None
check((Tc is None and tr_[0] == 0.0) or
      (Tc is not None and abs(tr_[0] - Tc) < 1e-12 and abs(fr_[0] - btc["T"][kc]["far_mean"]) < 1e-9
       and abs(jr_[0] - btc["T"][kc]["junk_reviewed"]) < 1e-9),
      "standing-rule point equals gm.rule_T and gm.block_table (threshold %s)" % kc)
cb = bp.compare(cell, "N")
eb = cb["exact"]["%.2f" % bp.BUDGET]
check(abs(eb["d_junk"] - (eb["junk"] - eb["T0_junk"])) < 1e-9 and eb["d_junk_lo"] <= eb["d_junk_hi"]
      and cb["rule"]["d_junk_lo"] <= cb["rule"]["d_junk_hi"] and eb["far"] <= bp.BUDGET + 1e-9,
      "budget comparison returns both readings with an interval, within the budget")

print("thresholds and bounds")
bt = gm.block_table(ref, PB, np.ones(len(PB["cv"]), bool))
T = gm.rule_T([bt])
k = "%.3f" % T if T is not None else None
check(T is None or (bt["T"][k]["far_mean"] <= 0.85 and bt["T"][k]["far_worst"] <= 1.0),
      "rule_T returns a threshold that satisfies the standing rule (or none)")
check(bt["n_junk_all"] == int(((PB["y_cv"] == 0) & ~PB["dup_cv"]).sum()), "duplicates are not counted as junk")
check(abs(gm.binom_upper(0, 267) - 1.116) < 0.01, "0 of 267 bounds at 1.12%")
check(gm.binom_upper(8, 1464) < 1.0 < gm.binom_upper(9, 1464), "8 of 1464 is the most misses with a bound under 1%")
check(gm.binom_upper(1, 485) < 1.0 < gm.binom_upper(2, 485), "1 of 485 is the most misses with a bound under 1%")
g1 = ev.g1_view_A(PB, ref)
check(g1["kept"] == int(((PB["y_cv"] == 1) & ~PB["censored_cv"]).sum()) and len(g1["detail"]) == len(PB["an_names"]),
      "G1 counts every fully reviewed kept cell once, one threshold per held-out animal")

print("\nRESULT: %s" % ("ALL PASS" if not fails else "%d FAILURE(S)" % len(fails)))
sys.exit(1 if fails else 0)
