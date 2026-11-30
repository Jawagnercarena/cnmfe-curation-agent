"""
test_s9_confirm_eval.py -- checks of the confirmation's evaluation code.
None of them reads a label of the 64 confirmation sessions.

  A  the analysis on synthetic rows, against brute force, and the four outcomes
  B  the session bookkeeping (counted / left out and why) in a temp directory
  C  a rehearsal on TRAINING-POOL sessions (cohort 5, censored), with this
     experiment's out-of-fold scores written as if they were frozen scores:
     the real label loader and the whole chain, compared with numbers computed
     straight from the frozen pool.  Skipped when the data root is not there.

Writes only into a temp directory.  Usage (valence python): python test_s9_confirm_eval.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402
import s5_eval as ev  # noqa: E402
import s9_confirm_eval as s9  # noqa: E402

fails = []


def check(cond, msg):
    print("  %s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        fails.append(msg)


def table(n_sess=60, per=40, seed=0, n_animals=6):
    rng = np.random.default_rng(seed)
    sess = np.repeat(np.arange(n_sess), per)
    n = len(sess)
    y = (rng.random(n) < 0.25).astype(int)
    xgb = np.clip(np.where(y == 1, rng.beta(5, 2, n), rng.beta(1.2, 6, n)), 0.02, 1.0)
    cnn = np.clip(np.where(y == 1, rng.beta(5, 2, n), rng.beta(1.2, 6, n)), 0.0, 1.0)
    cnn[rng.random(n) < 0.02] = np.nan
    dup = (y == 0) & (rng.random(n) < 0.05)
    sessions = [{"name": "s%02d" % i, "animal": "a%d" % (i % n_animals), "reviewer": "R%d" % (i % 2),
                 "min_corr": 0.7 if i % 3 else 0.6, "curation_equals_frozen_xgb": bool(i % 4),
                 "labels_present_at_scoring": False} for i in range(n_sess)]
    return {"sess": sess, "y": y, "dup": dup, "xgb": xgb, "cnn": cnn}, sessions


print("A  analysis on synthetic rows")
tab, sessions = table()
T_X, T_B, BASE = 0.04, 0.08, 0.02
R = s9.analyse(tab, sessions, T_X, T_B, BASE, n_boot=200, seed=3)
kept = (tab["y"] == 1)
junk = (tab["y"] == 0) & ~tab["dup"]
bl = np.where(np.isnan(tab["cnn"]), tab["xgb"], 0.5 * tab["xgb"] + 0.5 * tab["cnn"])
ok = True
for p in R["points"]:
    rj = np.array([(x < p["threshold"]) if p["policy"] == "X" else (x < BASE or b < p["threshold"])
                   for x, b in zip(tab["xgb"], bl)])
    ok = ok and p["missed"] == int((rj & kept).sum()) and p["junk_removed"] == int((rj & junk).sum()) \
        and p["kept"] == int(kept.sum()) and p["junk"] == int(junk.sum())
check(ok and len(R["points"]) == 6, "kept cells lost and junk removed at every reported threshold (row by row)")
check(R["n_junk"] == int(junk.sum()) and R["n_duplicate_deletes"] == int(tab["dup"].sum()),
      "duplicate deletes are neither kept nor junk")
check(all(R["q1"][k]["pass"] == (R["q1"][k]["miss_rate"] <= s9.BUDGET + 1e-9) for k in "XB")
      and abs(R["q1"]["X"]["miss_bound95"] - gm.binom_upper(R["q1"]["X"]["missed"], R["q1"]["X"]["kept"])) < 1e-12,
      "Q1 compares the pooled extra miss rate with the budget and prints the exact bound")


def brute_budget(score, budget):
    bj = bf = bt = 0.0
    k, j = score[kept], score[junk]
    for t in ev.MGRID:
        fr = 100.0 * float((k < t).mean())
        if fr <= budget + 1e-9:
            bj, bf, bt = 100.0 * float((j < t).mean()), fr, float(t)
    return bj, bf, bt


bx = brute_budget(tab["xgb"], s9.BUDGET)
bb = brute_budget(np.where(tab["xgb"] < BASE, 0.0, bl), s9.BUDGET)
q2 = R["q2"]
check(abs(q2["X"]["junk_rate"] - bx[0]) < 1e-9 and abs(q2["X"]["threshold"] - bx[2]) < 1e-12
      and abs(q2["B"]["junk_rate"] - bb[0]) < 1e-9 and abs(q2["B"]["miss_rate"] - bb[1]) < 1e-9
      and abs(q2["d_junk"] - (bb[0] - bx[0])) < 1e-9 and q2["B"]["miss_rate"] <= s9.BUDGET + 1e-9,
      "Q2: junk at the extra-miss budget, each arm at its largest threshold within it (brute force)")
check(all(np.array_equal(s9.budget_score("B", tab["xgb"], bl, BASE) < t, s9.reject("B", t, tab["xgb"], bl, BASE))
          for t in (0.03, 0.08, 0.2)), "the blend stage's budget score rejects exactly what the policy rejects")
m = ~tab["dup"]
Wf = ev.boot_weights({"sess_cv": tab["sess"]}, m, 200, 3)
d0 = []
for b in range(3):
    rep = np.repeat(np.arange(len(m)), Wf[b])
    kk, jj = kept[rep], junk[rep]
    vals = []
    for sc in (np.where(tab["xgb"] < BASE, 0.0, bl), tab["xgb"]):
        s_ = sc[rep]
        bj = 0.0
        for t in ev.MGRID:
            if 100.0 * float((s_[kk] < t).mean()) <= s9.BUDGET + 1e-9:
                bj = 100.0 * float((s_[jj] < t).mean())
        vals.append(bj)
    d0.append(vals[0] - vals[1])
pr = {pol: ev.prep(s9.budget_score(pol, tab["xgb"], bl, BASE)[None, :], tab["y"], m) for pol in "XB"}
dv = s9.bp.at_budget(pr["B"], Wf[:3, m], s9.BUDGET)[0][:, 0] - s9.bp.at_budget(pr["X"], Wf[:3, m], s9.BUDGET)[0][:, 0]
check(np.allclose(dv, d0, atol=1e-9), "a session resample re-chooses both thresholds (three resamples, brute force)")
R2 = s9.analyse(tab, sessions, T_X, T_B, BASE, n_boot=200, seed=3)
check(q2["d_junk_lo"] <= q2["d_junk_hi"] and R2["q2"]["d_junk_lo"] == q2["d_junk_lo"]
      and q2["pass"] == (q2["d_junk"] >= s9.GAIN_MIN - 1e-9 and q2["d_junk_lo"] > 0),
      "Q2 interval: ordered, reproducible, and the pass rule is +3 pp with the interval above zero")
eq = np.isin(tab["sess"], [i for i, s in enumerate(sessions) if s["curation_equals_frozen_xgb"]])
Rs = s9.analyse(tab, sessions, T_X, T_B, BASE, rows=eq, n_boot=0)
sub = {k: v[eq] for k, v in tab.items()}
check(Rs["q1"]["B"]["missed"] == int((s9.reject("B", T_B, sub["xgb"], bl[eq], BASE) & (sub["y"] == 1)).sum())
      and Rs["n_sessions"] == int(sum(s["curation_equals_frozen_xgb"] for s in sessions)),
      "the sensitivity analysis is the same analysis on the sessions curated by the frozen model")


def crafted(kind):
    """60 sessions x 50 rows; 10 kept (score high) and 40 junk per session."""
    n_s, per = 60, 50
    sess = np.repeat(np.arange(n_s), per)
    y = np.tile(np.r_[np.ones(10), np.zeros(40)], n_s).astype(int)
    r = np.tile(np.arange(per), n_s)
    xgb = np.where(y == 1, 0.9, 0.5 - 0.0005 * r)          # junk between 0.48 and 0.50
    xgb[r == 0] = 0.30                                      # one kept cell per session at 0.30: within the budget
    #                                                         XGBoost alone cannot go above 0.30 and removes no junk
    lowj = (y == 0) & (r < 30)                              # 20 of the 40 junk rows the CNN can see
    k2 = (y == 1) & ((r == 1) | (r == 2))
    if kind in ("confirmed", "ranks"):
        cnn = np.where(y == 1, 0.9, 0.5).astype(float)
        cnn[lowj] = -0.42                                   # blend about 0.03-0.04 for those
        if kind == "ranks":                                 # 2 kept per session with a blend of 0.06: lost at 0.08
            xgb[k2], cnn[k2] = 0.06, 0.06
    else:
        if kind == "stay":                                  # 2 kept per session below 0.04 for XGBoost
            xgb[k2] = 0.03
        cnn = xgb.copy()                                    # the blend adds nothing
    sessions_ = [{"name": "c%02d" % i, "animal": "a%d" % (i % 6), "reviewer": "R", "min_corr": 0.7,
                  "curation_equals_frozen_xgb": True, "labels_present_at_scoring": False} for i in range(n_s)]
    return {"sess": sess, "y": y, "dup": np.zeros(len(y), bool), "xgb": xgb, "cnn": cnn}, sessions_


want = {"confirmed": "BLEND CONFIRMED", "threshold": "THRESHOLD ONLY", "stay": "STAY",
        "ranks": "RANKS BETTER, THRESHOLD DID NOT HOLD; then THRESHOLD ONLY"}
got = {}
for kind in want:
    t_, s_ = crafted(kind)
    got[kind] = s9.analyse(t_, s_, T_X, T_B, BASE, n_boot=100, seed=1)
check(all(got[k]["outcome"] == want[k] for k in want),
      "the four outcomes of the protocol's table: %s" % {k: got[k]["outcome"] for k in want})
check(got["confirmed"]["q1"]["B"]["pass"] and got["confirmed"]["q2"]["pass"] and not got["ranks"]["q1"]["B"]["pass"]
      and got["ranks"]["q2"]["pass"] and not got["stay"]["q1"]["X"]["pass"] and not got["threshold"]["q2"]["pass"],
      "each outcome comes from the rules it should come from")
pa = got["stay"]["q1"]["X"]["per_animal"]
check(all(a["caution"] for a in pa) and not any(a["caution"] for a in got["confirmed"]["q1"]["X"]["per_animal"]),
      "CAUTION flags an animal with at least 3 extra misses above 1.0% of its kept cells, and only then")
md = s9.render({"created": "t", "s9_sha256": "0" * 64, "s9_sealed": "t", "protocol_sha256_sealed": "a" * 64,
                "protocol_sha256_now": "b" * 64, "n_listed": 64, "left_out": [["x", "no labels yet"]],
                "sessions": sessions, "n_scored_before_labels": 60, "n_curation_equals": 45, "all": R,
                "sensitivity": Rs, "splits": s9.splits(tab, sessions, T_X, T_B, BASE)}, "title")
check("## Outcome: " in md and "CHANGED SINCE THE SEAL" in md and all(ord(c) < 128 for c in md),
      "the report renders, in ASCII, and says when the protocol changed after its seal")

print("B  session bookkeeping in a temp directory")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    conf, root, excl = td / "conf", td / "data" / "3odor", td / "data" / ".excluded" / "3odor"
    (conf / "scores").mkdir(parents=True)
    root.mkdir(parents=True)
    excl.mkdir(parents=True)
    man = {"xgb_sha256": "x" * 64, "cnn_sha256": "c" * 64, "xgb_threshold": 0.02, "protocol_sha256": "p" * 64,
           "frozen": {"t_X": 0.04, "t_B": 0.08}}
    (conf / "manifest.json").write_text(json.dumps(man), encoding="ascii")
    names = ["good", "notrun", "retired", "nocur", "nolabels", "never", "recurated", "othermodel", "mismatch",
             "badlabels", "tampered"]
    (conf / "sessions.txt").write_text("\n".join(names) + "\n", encoding="ascii")
    truth = {}

    def make(name, n=12, ar=(1, 5), labels=True, score="live", model="x", rev_shift=False, tamper=False):
        sd = root / name
        sd.mkdir()
        rng = np.random.default_rng(len(name))
        np.savez(sd / "candidate_features.npz", feature_matrix=rng.random((n, 3)), auto_rejected=np.array(ar),
                 n_candidates=np.array([n]))
        ridx = np.setdiff1d(np.arange(n), ar)
        y = np.zeros(n, dtype=int)
        y[ridx[::2]] = 1
        rev = np.zeros(n, dtype=bool)
        rev[ridx] = True
        if rev_shift:
            rev[ar[0]] = True
        dup = np.zeros(n, dtype=bool)
        dup[ridx[1]] = True
        np.savez(sd / "labels_test.npz", y=y, rev=rev, dup=dup)
        if labels:
            (sd / "labels.mat").write_bytes(b"x")
        if score:
            sha = gm.sha256_file(sd / "candidate_features.npz") if score == "live" else "f" * 64
            sp = conf / "scores" / ("%s__%s.npz" % (name, sha[:8]))
            xgb, cnn = rng.random(n), rng.random(n)
            cnn[np.array(ar)] = np.nan
            np.savez(sp, xgb=xgb, cnn=cnn, auto_rejected=np.array(ar), review_idx=ridx, n_candidates=np.array([n]))
            sp.with_suffix(".json").write_text(json.dumps({
                "xgb_sha256": model * 64, "cnn_sha256": "c" * 64, "curation_equals_frozen_xgb": True,
                "labels_present_at_scoring": False,
                "scores_sha256": ("0" * 64) if tamper else gm.sha256_file(sp)}), encoding="ascii")
            truth[name] = (ridx, y, dup, xgb, cnn)

    make("good")
    (excl / "retired").mkdir()
    (root / "nocur").mkdir()
    make("nolabels", labels=False)
    make("never", score=None)
    make("recurated", score="other")
    make("othermodel", model="y")
    make("mismatch", rev_shift=True)
    make("badlabels")
    make("tampered", tamper=True)

    def loader(sd):
        if sd.name == "badlabels":
            return "labels do not load (test)"
        with np.load(sd / "labels_test.npz") as z:
            return {"y": z["y"], "rev": z["rev"], "dup": z["dup"]}

    t2, s2, left, listed, _m = s9.collect(conf, root, excl, loader, lambda n: "a1")
    why = dict(left)
    check([s["name"] for s in s2] == ["good"] and len(listed) == len(names), "only the session with matching labels and scores counts")
    exp = {"notrun": "not run yet", "retired": "retired", "nocur": "not curated", "nolabels": "no labels yet",
           "never": "NEVER SCORED", "recurated": "re-run or re-curated after it was scored",
           "othermodel": "scored with other models than the sealed ones",
           "mismatch": "labels do not match the scored review set", "badlabels": "labels do not load (test)",
           "tampered": "score file does not have its recorded hash"}
    check(why == exp, "every other session is left out with its reason")
    ridx, y, dup, xgb, cnn = truth["good"]
    check(np.array_equal(t2["y"], y[ridx]) and np.array_equal(t2["dup"], dup[ridx]) and np.allclose(t2["xgb"], xgb[ridx])
          and np.allclose(t2["cnn"], cnn[ridx]) and len(t2["sess"]) == len(ridx) and not np.isnan(t2["cnn"]).any(),
          "the rows are the review set, in candidate order, with labels and scores aligned")

print("C  rehearsal on training-pool sessions (not the confirmation sessions)")
try:
    rt = gm.rtlib()
    P = gm.load_pool("vCA1")
    S = ev.Scores(gm.SCORES)
    t0, c0 = S.get("T0", "S", "vCA1"), S.get("C0", "S", "vCA1")
    reachable = rt.DATA_ROOT["vCA1"].is_dir() and t0 is not None and c0 is not None
except Exception as e:                                       # noqa: BLE001
    reachable = False
    print("  skipped: %s" % e)
if not reachable:
    print("  skipped: data root or scores not reachable")
else:
    conf_names = {ln.strip() for ln in (gm.RESULTS / "confirm_3odor" / "sessions.txt").read_text(encoding="ascii").splitlines()}
    cohort = np.isin(P["s_animal"], gm.COHORT5) & P["s_testable"] & P["s_censored"]
    tasks = {}
    for i in np.where(cohort)[0]:
        tasks.setdefault(str(P["s_name"][i]).split("/")[0], []).append(int(i))
    task, idx = max(tasks.items(), key=lambda kv: len(kv[1]))
    names = [str(P["s_name"][i]).split("/")[1] for i in idx]
    check(not (set(names) & conf_names) and len(names) >= 10,
          "rehearsal sessions: %d censored cohort-5 sessions of task %s, none of them a confirmation session"
          % (len(names), task))
    with tempfile.TemporaryDirectory() as td:
        conf = Path(td) / "conf"
        (conf / "scores").mkdir(parents=True)
        (conf / "manifest.json").write_text(json.dumps({"xgb_sha256": "x" * 64, "cnn_sha256": "c" * 64,
                                                        "xgb_threshold": 0.02, "protocol_sha256": "p" * 64,
                                                        "frozen": {"t_X": 0.04, "t_B": 0.08}}), encoding="ascii")
        (conf / "sessions.txt").write_text("\n".join(names) + "\n", encoding="ascii")
        root = rt.DATA_ROOT["vCA1"] / task
        same_feat = True
        for i, name in zip(idx, names):
            r = P["sess_cv"] == i
            cand = P["cand"][P["cv"]][r]
            n = int(P["s_n_cand"][i])
            xg, cn = np.full(n, np.nan), np.full(n, np.nan)
            xg[cand], cn[cand] = t0[0][r], c0[0][r]
            sha = gm.sha256_file(root / name / "candidate_features.npz")
            same_feat = same_feat and sha == str(P["s_feat_sha"][i])
            sp = conf / "scores" / ("%s__%s.npz" % (name, sha[:8]))
            np.savez(sp, xgb=xg, cnn=cn, auto_rejected=np.setdiff1d(np.arange(n), cand[P["rev_cv"][r]]),
                     review_idx=np.sort(cand[P["rev_cv"][r]]), n_candidates=np.array([n]))
            sp.with_suffix(".json").write_text(json.dumps({
                "xgb_sha256": "x" * 64, "cnn_sha256": "c" * 64, "curation_equals_frozen_xgb": False,
                "labels_present_at_scoring": True, "scores_sha256": gm.sha256_file(sp)}), encoding="ascii")
        check(same_feat, "the rehearsal sessions' candidate files are the ones of the freeze")
        tab3, sess3, left3, _l, man3 = s9.collect(conf, root, rt.DATA_ROOT["vCA1"] / ".excluded" / task,
                                                  s9.trainer_loader(), lambda n: rt.animal_of("vCA1", n))
        check(len(sess3) == len(names) and not left3, "the real label loader counts all %d (left out: %s)"
              % (len(names), left3[:2]))
        R3 = s9.analyse(tab3, sess3, 0.04, 0.08, 0.02, n_boot=100, seed=1)
        # the same numbers straight from the frozen pool, without this module
        rows = np.isin(P["sess_cv"], idx) & P["rev_cv"] & ~P["dup_cv"]
        k3, j3 = rows & (P["y_cv"] == 1), rows & (P["y_cv"] == 0)
        b3 = np.where(np.isnan(c0[0]), t0[0], 0.5 * t0[0] + 0.5 * c0[0])
        rx, rb = t0[0] < 0.04, (t0[0] < 0.02) | (b3 < 0.08)
        check(R3["n_kept"] == int(k3.sum()) and R3["n_junk"] == int(j3.sum())
              and R3["q1"]["X"]["missed"] == int((rx & k3).sum()) and R3["q1"]["B"]["missed"] == int((rb & k3).sum())
              and R3["q1"]["X"]["junk_removed"] == int((rx & j3).sum())
              and R3["q1"]["B"]["junk_removed"] == int((rb & j3).sum()),
              "labels, duplicates and both policies equal the frozen pool: %d kept, %d junk; lost X %d, B %d; "
              "junk removed X %d, B %d" % (R3["n_kept"], R3["n_junk"], R3["q1"]["X"]["missed"], R3["q1"]["B"]["missed"],
                                          R3["q1"]["X"]["junk_removed"], R3["q1"]["B"]["junk_removed"]))
        md3 = s9.render({"created": "rehearsal", "s9_sha256": "0" * 64, "s9_sealed": "-",
                         "protocol_sha256_sealed": "p" * 64, "protocol_sha256_now": "p" * 64, "n_listed": len(names),
                         "left_out": [], "sessions": sess3, "n_scored_before_labels": 0, "n_curation_equals": 0,
                         "all": R3, "sensitivity": s9.analyse(tab3, sess3, 0.04, 0.08, 0.02, rows=np.zeros(len(tab3["y"]), bool), n_boot=0),
                         "splits": s9.splits(tab3, sess3, 0.04, 0.08, 0.02)}, "REHEARSAL on training-pool sessions")
        check("## Outcome: " in md3 and "No such session" in md3, "the report renders on real rows (rehearsal, not evidence)")
        print("  rehearsal outcome label (training-pool sessions, out-of-fold stand-ins; NOT a result): %s; Q1 X %.2f%%, "
              "B %.2f%%; Q2 %+.1f pp [%+.1f, %+.1f]" % (R3["outcome"], R3["q1"]["X"]["miss_rate"],
                                                        R3["q1"]["B"]["miss_rate"], R3["q2"]["d_junk"],
                                                        R3["q2"]["d_junk_lo"], R3["q2"]["d_junk_hi"]))

print("\nRESULT: %s" % ("ALL PASS" if not fails else "%d FAILURE(S)" % len(fails)))
sys.exit(1 if fails else 0)
