"""
s5_eval.py -- blends, tables and the three verdicts of the README.

Reads results/freeze/ and results/scores/ only.  Writes results/tables/eval.json
and RESULTS_TABLES.md beside this file (both regenerated on every run; they are
this script's own outputs).  Arms that have no score file yet are reported as
"pending", so the script can be run after the tabular stage and again after the
CNN stage.

Definitions (README, Metrics): testable rows, duplicates left out; AUC and junk
on reviewed rows; "matched" = at T0's false auto-reject (or junk) at the
deployed threshold of the area, searched on rt_lib.matched_operating_point's
grid; intervals = 90% percentile bootstrap over whole sessions, seeds averaged
inside each resample, the same resamples for both arms of a comparison.

Usage: python s5_eval.py [--boot 1000] [--scores-dir DIR] [--out-dir DIR]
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

MGRID = np.arange(0.001, 0.5005, 0.001)       # rt_lib.matched_operating_point's default grid
BASE_ARMS = ("T0", "T1", "C0", "C1")
BLENDS = {"B0": ("T0", "C0"), "B1": ("T1", "C1"), "B2": ("T0", "C1")}
MAIN_ARMS = ("T0", "T1", "C0", "C1", "B0", "B1", "B2")
MIN_CNN_SEEDS = 5       # README: "8 seeds planned, 5 is the minimum for a verdict"
DG_REF_T = 0.05


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

class Scores:
    def __init__(self, scores_dir):
        self.dir = Path(scores_dir)
        self.cache = {}

    def base(self, arm, view):
        k = (arm, view)
        if k not in self.cache:
            p = gm.score_path(arm, view, self.dir)
            self.cache[k] = gm.load_scores(arm, view, self.dir) if p.exists() else None
        return self.cache[k]

    def get(self, arm, view, area):
        """(n_seeds, n_cv) scores or None.  A blend takes the tabular score where
        the CNN has none (auto-rejected candidates of censored sessions)."""
        if arm in BLENDS:
            t, c = self.get(BLENDS[arm][0], view, area), self.get(BLENDS[arm][1], view, area)
            if t is None or c is None:
                return None
            n = min(len(t), len(c))
            t, c = t[:n], c[:n]
            out = 0.5 * t + 0.5 * c
            fb = np.isnan(c)
            out[fb] = t[fb]
            return out
        z = self.base(arm, view)
        if z is None or area not in z:
            return None
        return z[area]


def fallback_share(S, arm, view, area, P, rows):
    """Share of the block's reviewed rows where the blend's CNN half is missing."""
    if arm not in BLENDS:
        return None
    c = S.get(BLENDS[arm][1], view, area)
    t = S.get(BLENDS[arm][0], view, area)
    if c is None or t is None:
        return None
    m = rows & ~P["dup_cv"] & P["rev_cv"] & ~np.isnan(t[0])
    return float(np.isnan(c[0][m]).mean()) if m.any() else None


# ---------------------------------------------------------------------------
# Operating curves with session weights (point estimate = unit weights)
# ---------------------------------------------------------------------------

def prep(scores, y, m):
    """Per seed: kept / junk rows of the block sorted by score, and the full order."""
    s, yy = scores[:, m], y[m]
    ik, ij = np.where(yy == 1)[0], np.where(yy == 0)[0]
    out = []
    for sk in s:
        ok = ik[np.argsort(sk[ik], kind="stable")]
        oj = ij[np.argsort(sk[ij], kind="stable")]
        oa = np.argsort(sk, kind="stable")
        sa = sk[oa]
        out.append({"k_idx": ok, "k_s": sk[ok], "j_idx": oj, "j_s": sk[oj], "a_idx": oa, "a_pos": yy[oa] == 1,
                    "a_last": np.searchsorted(sa, sa, side="right") - 1})
    return out


def _pct_below(sorted_s, idx, Wm, ts):
    """(B, len(ts)): weighted % of the rows `idx` (sorted by score) with score < t."""
    cw = np.cumsum(Wm[:, idx], axis=1, dtype=float)
    cw = np.concatenate([np.zeros((len(Wm), 1)), cw], axis=1)
    k = np.searchsorted(sorted_s, ts, side="left")
    tot = cw[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100.0 * cw[:, k] / tot


def curves(pr, Wm, ts):
    """far, junk: (B, S, len(ts)) in %."""
    far = np.stack([_pct_below(p["k_s"], p["k_idx"], Wm, ts) for p in pr], axis=1)
    junk = np.stack([_pct_below(p["j_s"], p["j_idx"], Wm, ts) for p in pr], axis=1)
    return far, junk


def auc_w(pr, Wm):
    """(B, S) AUC with row weights; ties broken by sort order (scores are continuous)."""
    out = np.zeros((len(Wm), len(pr)))
    for i, p in enumerate(pr):
        w = Wm[:, p["a_idx"]].astype(float)
        wp, wn = w * p["a_pos"], w * ~p["a_pos"]
        below = np.cumsum(wn, axis=1) - wn
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, i] = (wp * below).sum(axis=1) / (wp.sum(axis=1) * wn.sum(axis=1))
    return out


def ap_junk_w(pr, Wm):
    """(B, S) PR-AUC (average precision) with JUNK (label 0) as the positive class
    and a low score meaning junk, with row weights.  Rows are walked from the
    lowest score up; precision = junk weight so far / all weight so far, taken at
    the end of each group of tied scores, and summed over the recall steps --
    sklearn's average_precision_score(y == 0, -score, sample_weight=w).
    Report-only (README, Amendment 1)."""
    out = np.zeros((len(Wm), len(pr)))
    for i, p in enumerate(pr):
        w = Wm[:, p["a_idx"]].astype(float)
        wj = w * ~p["a_pos"]
        tp, cw = np.cumsum(wj, axis=1), np.cumsum(w, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(cw > 0, tp / cw, 0.0)[:, p["a_last"]]
            out[:, i] = (wj * prec).sum(axis=1) / wj.sum(axis=1)
    return out


def ap_junk(y, s):
    """The same quantity for one score vector, straight from sklearn."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y == 0, -s))


def matched_from(far_ref, junk_ref, far_new, junk_new):
    """far_ref, junk_ref: (B, S) of the anchor at its threshold; far_new, junk_new:
    (B, S, G) curves of the arm.  Returns (junk of the arm at the largest grid
    threshold with far <= far_ref, far of the arm at the smallest grid threshold
    with junk >= junk_ref), each (B, S), nan where no threshold qualifies --
    rt_lib.matched_operating_point's definition."""
    G = far_new.shape[-1]
    ok = far_new <= far_ref[..., None]
    j = G - 1 - np.argmax(ok[..., ::-1], axis=-1)
    jn = np.take_along_axis(junk_new, j[..., None], axis=-1)[..., 0]
    jn = np.where(ok.any(axis=-1), jn, np.nan)
    ok2 = junk_new >= junk_ref[..., None]
    i = np.argmax(ok2, axis=-1)
    fn = np.take_along_axis(far_new, i[..., None], axis=-1)[..., 0]
    fn = np.where(ok2.any(axis=-1), fn, np.nan)
    return jn, fn


def boot_weights(P, rows, n_boot, seed):
    """(n_boot, n_cv) session-resampling multiplicities, zero outside `rows`."""
    rng = np.random.default_rng(seed)
    sess = P["sess_cv"]
    us = np.unique(sess[rows])
    cnt = rng.multinomial(len(us), np.full(len(us), 1.0 / len(us)), size=n_boot)
    lut = np.zeros((n_boot, int(sess.max()) + 1), dtype=np.int32)
    lut[:, us] = cnt
    W = lut[:, sess]
    W[:, ~rows] = 0
    return W


def nanmean0(a, axis):
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(a, axis=axis)


class Cell:
    """One area x view x block: the anchor (T0 at its deployed threshold) and
    every arm on the rows that all of them score."""

    def __init__(self, P, arms: dict, rows, t_ref, n_boot=0, seed=0):
        self.P, self.t_ref = P, t_ref
        m = rows & ~P["dup_cv"] & P["rev_cv"]
        for s in arms.values():
            m = m & ~np.isnan(s).any(axis=0)
        self.m = m
        self.y = P["y_cv"]
        self.n_seeds = min(len(s) for s in arms.values())
        self.arms = {a: s[:self.n_seeds] for a, s in arms.items()}
        self.n_pos, self.n_junk = int((self.y[m] == 1).sum()), int((self.y[m] == 0).sum())
        self.n_sessions = int(len(np.unique(P["sess_cv"][m]))) if m.any() else 0
        self.ok = self.n_pos > 0 and self.n_junk > 0
        self.pr = {a: prep(s, self.y, m) for a, s in self.arms.items()} if self.ok else {}
        self.W1 = np.ones((1, int(m.sum())))
        self.WB = None
        if self.ok and n_boot > 0 and self.n_sessions >= 5:
            self.WB = boot_weights(P, m, n_boot, seed)[:, m]

    def _stats(self, arm, W):
        """auc (B,S); far / junk at t_ref (B,S); junk at the anchor's far and far at
        the anchor's junk (B,S)."""
        ts = np.array([self.t_ref])
        fr, jr = curves(self.pr["T0"], W, ts)
        fr, jr = fr[..., 0], jr[..., 0]
        fa, ja = curves(self.pr[arm], W, ts)
        fc, jc = curves(self.pr[arm], W, MGRID)
        jn, fn = matched_from(fr, jr, fc, jc)
        return {"auc": auc_w(self.pr[arm], W), "ap": ap_junk_w(self.pr[arm], W), "far_T": fa[..., 0],
                "junk_T": ja[..., 0], "junk_at_ref_far": jn, "far_at_ref_junk": fn}

    def arm(self, arm):
        from sklearn.metrics import roc_auc_score
        st = self._stats(arm, self.W1)
        m = self.m
        aucs = [float(roc_auc_score(self.y[m], s[m])) for s in self.arms[arm]]
        aps = [ap_junk(self.y[m], s[m]) for s in self.arms[arm]]
        return {"auc_mean": float(np.mean(aucs)), "auc_min": float(np.min(aucs)), "auc_max": float(np.max(aucs)),
                "auc_sd": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else float("nan"), "auc_seeds": aucs,
                "ap_junk_mean": float(np.mean(aps)), "ap_junk_seeds": aps,
                "ap_junk_sd": float(np.std(aps, ddof=1)) if len(aps) > 1 else float("nan"),
                "junk_share": float(self.n_junk) / float(self.n_pos + self.n_junk),
                "far_T": float(st["far_T"].mean()), "far_T_worst": float(st["far_T"].max()),
                "junk_T": float(st["junk_T"].mean()),
                "junk_at_ref_far": float(nanmean0(st["junk_at_ref_far"], 1)[0]),
                "far_at_ref_junk": float(nanmean0(st["far_at_ref_junk"], 1)[0]),
                "junk_at_ref_far_seeds": st["junk_at_ref_far"][0].tolist()}

    def compare(self, new, ref):
        """new - ref: paired over seeds, with the 90% session-bootstrap interval."""
        from sklearn.metrics import roc_auc_score
        m = self.m
        d_auc = np.array([roc_auc_score(self.y[m], a[m]) - roc_auc_score(self.y[m], b[m])
                          for a, b in zip(self.arms[new], self.arms[ref])])
        d_ap = np.array([ap_junk(self.y[m], a[m]) - ap_junk(self.y[m], b[m])
                         for a, b in zip(self.arms[new], self.arms[ref])])
        sn, sr = self._stats(new, self.W1), self._stats(ref, self.W1)
        dj_seeds = sn["junk_at_ref_far"][0] - sr["junk_at_ref_far"][0]
        out = {"d_auc": float(d_auc.mean()), "d_auc_min": float(d_auc.min()),
               "d_auc_n_pos": int((d_auc > 0).sum()), "n_seeds": int(len(d_auc)),
               "d_ap_junk": float(d_ap.mean()), "d_ap_junk_min": float(d_ap.min()),
               "d_ap_junk_n_pos": int((d_ap > 0).sum()),
               "d_auc_se_seeds": float(d_auc.std(ddof=1) / np.sqrt(len(d_auc))) if len(d_auc) > 1 else float("nan"),
               "d_junk": float(nanmean0(sn["junk_at_ref_far"], 1)[0] - nanmean0(sr["junk_at_ref_far"], 1)[0]),
               "d_junk_min": float(np.nanmin(dj_seeds)) if np.isfinite(dj_seeds).any() else float("nan"),
               "d_far_at_ref_junk": float(nanmean0(sn["far_at_ref_junk"], 1)[0] - nanmean0(sr["far_at_ref_junk"], 1)[0])}
        if self.WB is not None:
            bn, br = self._stats(new, self.WB), self._stats(ref, self.WB)
            da = nanmean0(bn["auc"] - br["auc"], 1)
            dj = nanmean0(bn["junk_at_ref_far"], 1) - nanmean0(br["junk_at_ref_far"], 1)
            dp = nanmean0(bn["ap"] - br["ap"], 1)
            for key, v in (("d_auc", da), ("d_junk", dj), ("d_ap_junk", dp)):
                v = v[np.isfinite(v)]
                lo, hi = (np.percentile(v, [5, 95]) if len(v) else (np.nan, np.nan))
                out[key + "_lo"], out[key + "_hi"] = float(lo), float(hi)
            out["n_boot"] = int(len(self.WB))
        return out


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------

def blocks_of(P):
    n = len(P["cv"])
    coh = np.isin(P["an_cv"], gm.COHORT5)
    cen = P["censored_cv"]
    b = {"all": np.ones(n, dtype=bool), "fully_reviewed": ~cen, "censored": cen}
    if coh.any():
        b["cohort5_fully_reviewed"] = coh & ~cen
        b["cohort5_censored"] = coh & cen
        b["other_animals_fully_reviewed"] = ~coh & ~cen
    return b


def primary_block(area):
    return "fully_reviewed" if area in ("vCA1", "DG_AL") else "all"


def t_deployed(area, man):
    return DG_REF_T if area == "DG_AL" else float(man["areas"][area]["joblib"]["reject_threshold"])


# ---------------------------------------------------------------------------
# G1
# ---------------------------------------------------------------------------

def g1_view_A(P, scores):
    """Leave-animal-out threshold: for each animal, the standing rule on the
    view-A scores of the other animals, counted on the animal's fully reviewed
    sessions."""
    y, rev, dup, cen, an = P["y_cv"], P["rev_cv"], P["dup_cv"], P["censored_cv"], P["an_cv"]
    nS = len(scores)
    miss = np.zeros(nS)
    junk_hit = np.zeros(nS)
    kept = junk = 0
    per = []
    for a in P["an_names"]:
        others = an != a
        T = gm.rule_T([gm.block_table(scores, P, others)]) if others.any() else None
        mine = (an == a) & ~cen
        k = mine & (y == 1)
        j = mine & (y == 0) & ~dup & rev
        if T is None:
            mi, jh = np.zeros(nS), np.zeros(nS)
        else:
            mi = np.array([((s < T) & k).sum() for s in scores], dtype=float)
            jh = np.array([((s < T) & j).sum() for s in scores], dtype=float)
        miss += mi
        junk_hit += jh
        kept += int(k.sum())
        junk += int(j.sum())
        per.append({"animal": str(a), "T": T, "kept": int(k.sum()), "miss_mean": float(mi.mean()),
                    "miss_worst": float(mi.max()), "junk": int(j.sum()), "junk_hit_mean": float(jh.mean()),
                    "sessions": int(len(np.unique(P["sess_cv"][mine])))})
    return _g1_pack(miss, junk_hit, kept, junk, per)


def g1_view_P(P, scores_P, scores_sept):
    """Threshold from the September pool alone (view A on it), counted on the
    fully reviewed cohort-5 sessions scored by the view-P models."""
    y, rev, dup, cen = P["y_cv"], P["rev_cv"], P["dup_cv"], P["censored_cv"]
    sept_rows = ~np.isnan(scores_sept).any(axis=0)
    T = gm.rule_T([gm.block_table(scores_sept, P, sept_rows)])
    mine = np.isin(P["an_cv"], gm.COHORT5) & ~cen & ~np.isnan(scores_P).any(axis=0)
    k = mine & (y == 1)
    j = mine & (y == 0) & ~dup & rev
    nS = len(scores_P)
    if T is None:
        mi, jh = np.zeros(nS), np.zeros(nS)
    else:
        mi = np.array([((s < T) & k).sum() for s in scores_P], dtype=float)
        jh = np.array([((s < T) & j).sum() for s in scores_P], dtype=float)
    per = [{"T": T, "kept": int(k.sum()), "junk": int(j.sum()), "n_seeds_threshold": int(len(scores_sept)),
            "sessions": int(len(np.unique(P["sess_cv"][mine])))}]
    out = _g1_pack(mi, jh, int(k.sum()), int(j.sum()), per)
    out["T"] = T
    return out


def _g1_pack(miss, junk_hit, kept, junk, per):
    mm = float(miss.mean())
    return {"kept": kept, "miss_mean": mm, "miss_worst": float(miss.max()),
            "far": 100.0 * mm / max(kept, 1), "far_worst": 100.0 * float(miss.max()) / max(kept, 1),
            "far_upper95": gm.binom_upper(mm, kept), "junk": junk,
            "junk_caught": 100.0 * float(junk_hit.mean()) / max(junk, 1), "detail": per, "n_seeds": int(len(miss))}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(scores_dir, n_boot):
    man = gm.load_manifest()
    pools = {a: gm.load_pool(a) for a in gm.AREAS}
    S = Scores(scores_dir)
    R = {"created": dt.datetime.now().isoformat(timespec="seconds"), "readme_sha256_at_freeze": man["readme_sha256"],
         "readme_sha256_now": gm.sha256_file(HERE / "README.md"), "n_boot": n_boot,
         "arms_present": {}, "cells": {}, "lanes": {}, "g1": {}, "g2": {}, "g3": {}, "groups": {}, "followup": {}}
    for arm in BASE_ARMS + ("T0aa", "T0c13", "T1c13", "T0nb", "T1nb"):
        R["arms_present"][arm] = sorted(v for v in ("S", "A", "P", "X", "Ssept", "Asept") if S.base(arm, v) is not None)
    R["cnn_seeds"] = {}
    for arm in ("C0", "C1"):
        for v in ("S", "A", "P"):
            z = S.base(arm, v)
            R["cnn_seeds"]["%s %s" % (arm, v)] = 0 if z is None else int(min(len(x) for x in z.values()))

    # ---- main cells: area x view x block --------------------------------
    for area in gm.AREAS:
        P = pools[area]
        t_ref = t_deployed(area, man)
        for view in ("S", "A", "P", "X"):
            anchor_view = view if view != "X" else "S"       # X has no per-area arm: anchor = T0 of view S
            t0 = S.get("T0", anchor_view, area)
            if t0 is None:
                continue
            arms = {"T0": t0}
            for arm in MAIN_ARMS[1:]:
                s = S.get(arm, view, area)
                if s is not None:
                    arms[arm] = s
            if view == "X" and len(arms) == 1:
                continue
            for bname, rows in blocks_of(P).items():
                # each arm is compared with T0 on the rows both score (the CNN has
                # no input for auto-rejected candidates)
                cell = {}
                for arm in arms:
                    c = Cell(P, {"T0": arms["T0"], arm: arms[arm]} if arm != "T0" else {"T0": arms["T0"]},
                             rows, t_ref, n_boot if bname in ("all", "fully_reviewed", "cohort5_fully_reviewed") else 0,
                             seed=17)
                    if not c.ok:
                        continue
                    e = c.arm(arm)
                    e.update({"n_pos": c.n_pos, "n_junk": c.n_junk, "n_sessions": c.n_sessions, "n_seeds": c.n_seeds,
                              "fallback": fallback_share(S, arm, view, area, P, rows)})
                    bt = gm.block_table(arms[arm][:c.n_seeds], P, rows)
                    e["rule_T"] = gm.rule_T([bt])
                    if e["rule_T"] is not None:
                        k = "%.3f" % e["rule_T"]
                        e["rule_far"], e["rule_far_worst"] = bt["T"][k]["far_mean"], bt["T"][k]["far_worst"]
                        e["rule_junk"] = bt["T"][k]["junk_reviewed"]
                    if arm != "T0":
                        e["vs_T0"] = c.compare(arm, "T0")
                        e["T0_same_rows"] = c.arm("T0")
                    cell[arm] = e
                # global against its per-area counterpart, on common rows
                for new, ref in (("B1", "B0"), ("C1", "C0")):
                    if new in arms and ref in arms:
                        c = Cell(P, {"T0": arms["T0"], new: arms[new], ref: arms[ref]}, rows, t_ref,
                                 n_boot if bname in ("all", "fully_reviewed") else 0, seed=17)
                        if c.ok:
                            cell[new]["vs_" + ref] = c.compare(new, ref)
                if cell:
                    R["cells"]["%s|%s|%s" % (area, view, bname)] = cell

    # ---- side lanes ------------------------------------------------------
    for area in gm.AREAS:
        P = pools[area]
        t_ref = t_deployed(area, man)
        rows = blocks_of(P)[primary_block(area)]
        for view in ("S", "A"):
            t0 = S.get("T0", view, area)
            if t0 is None:
                continue
            lane = {}
            for new, ref in (("T0aa", "T0"), ("T0c13", "T0"), ("T1c13", "T0c13"), ("T0nb", "T0"), ("T1nb", "T0nb"),
                             ("T1", "T0")):
                sn, sr = S.get(new, view, area), S.get(ref, view, area)
                if sn is None or sr is None:
                    continue
                c = Cell(P, {"T0": t0, new: sn, ref: sr} if ref != "T0" else {"T0": t0, new: sn}, rows, t_ref, 0)
                if c.ok:
                    lane["%s-%s" % (new, ref)] = c.compare(new, ref)
            R["lanes"]["%s|%s" % (area, view)] = lane

    # ---- G2 ---------------------------------------------------------------
    for area in gm.GATED:
        key = "%s|S|%s" % (area, primary_block(area))
        e = R["cells"].get(key, {}).get("B0")
        if e is None:
            R["g2"][area] = {"verdict": "pending (no CNN scores)"}
            continue
        v = e["vs_T0"]
        ok = v["d_auc"] >= 0.005 and v["d_auc_n_pos"] == v["n_seeds"] and v["d_junk"] >= 3.0
        R["g2"][area] = {"block": primary_block(area), "verdict": "PASS" if ok else "FAIL", "vs_T0": v,
                         "censored_evidence": area == "BLA", "n_pos": e["n_pos"], "n_sessions": e["n_sessions"]}

    # ---- G3 ---------------------------------------------------------------
    for new, ref in (("T1", "T0"), ("B1", "B0")):
        res, pend = {}, False
        for area in gm.GATED:
            for view in ("S", "A"):
                e = R["cells"].get("%s|%s|%s" % (area, view, primary_block(area)), {}).get(new)
                v = None if e is None else e.get("vs_" + ref)
                if v is None:
                    pend = True
                    continue
                pt = v["d_auc"] >= -0.002 and v["d_junk"] >= -1.0
                bd = ("d_auc_lo" in v and v["d_auc_lo"] >= -0.005 and v["d_junk_lo"] >= -3.0)
                res["%s|%s" % (area, view)] = {"verdict": "NOT WORSE" if (pt and bd) else ("INCONCLUSIVE" if pt else "WORSE"),
                                              "cmp": v}
        if pend and not res:
            R["g3"]["%s vs %s" % (new, ref)] = {"verdict": "pending", "cells": {}}
        else:
            vs = [c["verdict"] for c in res.values()]
            overall = ("WORSE" if "WORSE" in vs else "INCONCLUSIVE" if "INCONCLUSIVE" in vs else "NOT WORSE")
            R["g3"]["%s vs %s" % (new, ref)] = {"verdict": overall + (" (incomplete)" if pend else ""), "cells": res}

    # ---- G1 ---------------------------------------------------------------
    for area in gm.AREAS:
        P = pools[area]
        out = {}
        for arm in MAIN_ARMS:
            sA = S.get(arm, "A", area)
            if sA is None:
                continue
            e = {"view_A": g1_view_A(P, sA)}
            sP, sSe = S.get(arm, "P", area), S.get(arm, "Asept", area)
            if area == "vCA1" and sP is not None and sSe is not None:
                e["view_P"] = g1_view_P(P, sP, sSe)
            out[arm] = e
        if area == "vCA1":
            t0 = out.get("T0")
            for arm, e in out.items():
                if "view_P" not in e:
                    e["verdict"] = "pending (no view-P threshold scores)"
                    continue
                a, p = e["view_A"], e["view_P"]
                pts = a["far"] <= 1.0 and p["far"] <= 1.0
                e["verdict"] = ("PASS" if (pts and a["far_upper95"] < 1.0) else
                                "CONSISTENT WITH 1%, NOT SHOWN" if pts else "FAIL")
                if arm != "T0" and t0 is not None and "view_P" in t0:
                    e["gain_vs_T0"] = {"junk_A": a["junk_caught"] - t0["view_A"]["junk_caught"],
                                       "junk_P": p["junk_caught"] - t0["view_P"]["junk_caught"]}
                    if pts and e["gain_vs_T0"]["junk_A"] <= 0 and e["gain_vs_T0"]["junk_P"] <= 0:
                        e["verdict"] += " (safe, no gain)"
        R["g1"][area] = out

    # ---- per group (view S and A, reviewed AUC + far at the area's deployed T) --
    for area in gm.AREAS:
        P = pools[area]
        sess = P["sess_cv"]
        tags = {"animal": P["an_cv"], "prep": P["s_prep"][sess], "reviewer": P["s_reviewer"][sess],
                "seed_lt_070": np.where(P["s_min_corr"][sess] < 0.70, "below 0.70",
                                        np.where(np.isnan(P["s_min_corr"][sess]), "unknown", "0.70 or above"))}
        for view in ("S", "A"):
            for tname, tag in tags.items():
                tab = {}
                for g in sorted(set(tag.tolist())):
                    rows = tag == g
                    row = {"n_sessions": int(len(np.unique(sess[rows]))), "n_pos": int(((P["y_cv"] == 1) & rows).sum()),
                           "n_fully_reviewed_sessions": int(len(np.unique(sess[rows & ~P["censored_cv"]])))}
                    for arm in MAIN_ARMS:
                        s = S.get(arm, view, area)
                        if s is None:
                            continue
                        m = rows & ~P["dup_cv"] & P["rev_cv"]
                        row[arm] = float(np.nanmean([gm.auc_rows(P["y_cv"], x, m) for x in s]))
                    tab[str(g)] = row
                R["groups"]["%s|%s|%s" % (area, view, tname)] = tab

    # ---- follow-up trigger inputs ---------------------------------------
    fu = {}
    P = pools["vCA1"]
    coh_full = np.isin(P["an_cv"], gm.COHORT5) & ~P["censored_cv"]
    lc = {}
    for arm in ("T0", "T1", "C0", "C1", "B0", "B1"):
        sP, sA = S.get(arm, "P", "vCA1"), S.get(arm, "A", "vCA1")
        if sP is None or sA is None:
            continue
        m = coh_full & ~P["dup_cv"] & P["rev_cv"] & ~np.isnan(sP).any(axis=0) & ~np.isnan(sA).any(axis=0)
        aP = float(np.mean([gm.auc_rows(P["y_cv"], x, m) for x in sP]))
        aA = float(np.mean([gm.auc_rows(P["y_cv"], x, m) for x in sA]))
        lc[arm] = {"auc_sept_models": aP, "auc_today_models_animal_held_out": aA, "gain": aA - aP,
                   "n_pos": int(((P["y_cv"] == 1) & m).sum()), "n_rows": int(m.sum())}
    fu["learning_curve_cohort5_fully_reviewed"] = lc
    # the three pre-declared signals (README, Follow-up trigger)
    alone = {}
    for area in gm.GATED:
        for arm in ("C0", "C1"):
            e = R["cells"].get("%s|S|fully_reviewed" % area, {}).get(arm)
            if e is not None:
                alone["%s %s" % (area, arm)] = {"d_auc": e["vs_T0"]["d_auc"], "n_pos": e["n_pos"],
                                                 "d_auc_lo": e["vs_T0"].get("d_auc_lo"),
                                                 "d_auc_hi": e["vs_T0"].get("d_auc_hi")}
    if alone:
        g1v = [e.get("verdict", "") for e in R["g1"].get("vCA1", {}).values()]
        s1 = any(v["d_auc"] < 0 for v in alone.values())
        s2 = (R["g2"].get("vCA1", {}).get("verdict") == "FAIL") or (bool(g1v) and all(v.startswith("FAIL") for v in g1v))
        s3 = None
        if "C0" in lc and "T0" in lc:
            s3 = bool(lc["C0"]["gain"] <= lc["T0"]["gain"])
        fu["trigger"] = {"cnn_alone_vs_T0_fully_reviewed_view_S": alone,
                         "signal_1_cnn_alone_below_T0": bool(s1),
                         "signal_2_g2_vCA1_fails_or_g1_fails_for_every_arm": bool(s2),
                         "signal_3_cnn_gains_no_more_than_xgboost_from_new_data": s3,
                         "fired": bool(s1 or s2 or s3)}
    # the CNN's worst errors on fully reviewed sessions (view S), for a redesign
    worst = []
    for area in gm.AREAS:
        P = pools[area]
        c0, t0, c1 = S.get("C0", "S", area), S.get("T0", "S", area), S.get("C1", "S", area)
        if c0 is None or t0 is None:
            continue
        m = ~P["censored_cv"] & ~P["dup_cv"] & ~np.isnan(c0).any(axis=0)
        cm, tm = c0.mean(axis=0), t0[:len(c0)].mean(axis=0)
        c1m = c1.mean(axis=0) if c1 is not None else np.full(len(cm), np.nan)
        sess = P["sess_cv"]
        for label, sel, order in (("kept cell scored low", m & (P["y_cv"] == 1), np.argsort(cm)),
                                  ("delete scored high", m & (P["y_cv"] == 0), np.argsort(-cm))):
            for r in [i for i in order if sel[i]][:60]:
                worst.append({"area": area, "kind": label, "session": str(P["s_name"][sess[r]]),
                              "candidate": int(P["cand"][P["cv"][r]]), "C0": float(cm[r]), "T0": float(tm[r]),
                              "C1": float(c1m[r]), "animal": str(P["an_cv"][r]),
                              "prep": str(P["s_prep"][sess[r]]), "min_corr": float(P["s_min_corr"][sess[r]]),
                              "area_px": float(P["X"][P["cv"][r], 0]),
                              "session_candidates": int(P["s_n_cand"][sess[r]])})
    fu["cnn_worst_errors"] = worst
    R["followup"] = fu
    return R, pools, man


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def f(x, nd=4, plus=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return ("%+." + str(nd) + "f") % x if plus else ("%." + str(nd) + "f") % x


def render(R, pools, man):
    L = []
    w = L.append
    w("# Global model validation -- tables")
    w("")
    w("Generated %s by `s5_eval.py` from `results/scores/`. Rules: `README.md` (sha256 at the freeze %s; now %s%s)."
      % (R["created"], R["readme_sha256_at_freeze"][:12], R["readme_sha256_now"][:12],
         "" if R["readme_sha256_at_freeze"] == R["readme_sha256_now"] else " -- CHANGED SINCE THE FREEZE, see Amendments"))
    w("")
    w("Arms with scores: " + "; ".join("%s (%s)" % (a, ", ".join(v)) for a, v in R["arms_present"].items() if v))
    missing = [a for a, v in R["arms_present"].items() if not v]
    if missing:
        w("")
        w("PENDING (no score file yet): " + ", ".join(missing))
    w("")
    w("## Verdicts")
    w("")
    cs = R.get("cnn_seeds", {})
    if cs and 0 < max(cs.values()) and min(cs.values()) < MIN_CNN_SEEDS:
        w("**PROVISIONAL -- complete CNN seeds: %s. The README needs %d for a verdict; every line below that "
          "involves C0, C1 or a blend is a progress readout, not a verdict.**"
          % (", ".join("%s %d" % kv for kv in cs.items()), MIN_CNN_SEEDS))
        w("")
    for area, g in R["g2"].items():
        if "vs_T0" in g:
            v = g["vs_T0"]
            w("- **G2 %s** (B0 vs T0, view S, block %s, %d sessions / %d kept%s): **%s** -- AUC %s (min %s, %d/%d seeds positive), junk at matched false auto-reject %s pp"
              % (area, g["block"], g["n_sessions"], g["n_pos"], ", censored evidence" if g["censored_evidence"] else "",
                 g["verdict"], f(v["d_auc"], 4, True), f(v["d_auc_min"], 4, True), v["d_auc_n_pos"], v["n_seeds"],
                 f(v["d_junk"], 1, True)))
        else:
            w("- **G2 %s**: %s" % (area, g["verdict"]))
    for name, g in R["g3"].items():
        w("- **G3 %s**: **%s**" % (name, g["verdict"]))
        for cell, c in g["cells"].items():
            v = c["cmp"]
            w("    - %s: %s -- AUC %s [%s, %s], junk at matched false auto-reject %s pp [%s, %s]"
              % (cell, c["verdict"], f(v["d_auc"], 4, True), f(v.get("d_auc_lo"), 4, True), f(v.get("d_auc_hi"), 4, True),
                 f(v["d_junk"], 1, True), f(v.get("d_junk_lo"), 1, True), f(v.get("d_junk_hi"), 1, True)))
    g1 = R["g1"].get("vCA1", {})
    for arm, e in g1.items():
        a = e["view_A"]
        line = ("- **G1 %s**: **%s** -- animals held out: %.1f of %d kept missed = %s%% (worst seed %s%%, 95%% bound %s%%), junk caught %s%%"
                % (arm, e.get("verdict", "n/a"), a["miss_mean"], a["kept"], f(a["far"], 2), f(a["far_worst"], 2),
                   f(a["far_upper95"], 2), f(a["junk_caught"], 1)))
        if "view_P" in e:
            p = e["view_P"]
            line += ("; cohort 5 with September training: threshold %s, %.1f of %d = %s%% (worst %s%%), junk caught %s%%"
                     % (p["T"], p["miss_mean"], p["kept"], f(p["far"], 2), f(p["far_worst"], 2), f(p["junk_caught"], 1)))
        w(line)
    w("")
    w("## Cells")
    w("")
    w("Per arm: reviewed AUC (mean over seeds); false auto-reject and junk caught at the area's deployed threshold "
      "(not comparable across arms whose score scale differs); junk at T0's false auto-reject (matched); the "
      "standing-rule threshold on this block and junk at it; difference to T0 with the 90% session-bootstrap interval. "
      "Each arm is compared with T0 on the rows both score.")
    w("")
    w("AUC is ROC-AUC with a kept cell as the positive class. PR-AUC junk (report-only, README Amendment 1; it gates "
      "nothing) is the average precision with a reviewed delete as the positive class and a low score meaning junk: "
      "the precision of an auto-reject list averaged over how much of the junk it has reached. Its chance level is "
      "the junk share of the block, printed in each heading, so it is not comparable between blocks or areas; "
      "'(n/N)' counts the seeds with a positive difference.")
    for key in sorted(R["cells"]):
        cell = R["cells"][key]
        area, view, bname = key.split("|")
        t0 = cell.get("T0")
        if t0 is None:
            continue
        w("")
        w("### %s, view %s, %s (%d sessions, %d kept, %d reviewed deletes; reference threshold %s; junk share %s)"
          % (area, view, bname, t0["n_sessions"], t0["n_pos"], t0["n_junk"], t_deployed(area, man),
             f(t0["junk_share"], 3)))
        w("")
        w("| arm | seeds | AUC | AUC sd | far at T | junk at T | junk at T0 far | rule T | far / junk at rule T | AUC vs T0 [90%] | junk vs T0 [90%] | PR-AUC junk | PR-AUC junk vs T0 [90%] | CNN missing |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in MAIN_ARMS:
            e = cell.get(arm)
            if e is None:
                continue
            v = e.get("vs_T0")
            w("| %s | %d | %s | %s | %s%% | %s%% | %s%% | %s | %s | %s | %s | %s | %s | %s |" % (
                arm, e["n_seeds"], f(e["auc_mean"]), f(e["auc_sd"]), f(e["far_T"], 2), f(e["junk_T"], 1),
                f(e["junk_at_ref_far"], 1), e["rule_T"] if e["rule_T"] is not None else "none",
                ("%s%% / %s%%" % (f(e.get("rule_far"), 2), f(e.get("rule_junk"), 1))) if e["rule_T"] is not None else "-",
                ("%s [%s, %s] (%d/%d)" % (f(v["d_auc"], 4, True), f(v.get("d_auc_lo"), 4, True), f(v.get("d_auc_hi"), 4, True),
                                         v["d_auc_n_pos"], v["n_seeds"])) if v else "-",
                ("%s [%s, %s]" % (f(v["d_junk"], 1, True), f(v.get("d_junk_lo"), 1, True), f(v.get("d_junk_hi"), 1, True))) if v else "-",
                f(e["ap_junk_mean"]),
                ("%s [%s, %s] (%d/%d)" % (f(v["d_ap_junk"], 4, True), f(v.get("d_ap_junk_lo"), 4, True),
                                         f(v.get("d_ap_junk_hi"), 4, True), v["d_ap_junk_n_pos"], v["n_seeds"])) if v else "-",
                ("%.1f%%" % (100 * e["fallback"])) if e.get("fallback") is not None else "-"))
    w("")
    w("## Side lanes (primary block of each area; new - reference, mean over seeds)")
    w("")
    w("| area, view | comparison | AUC | min seed | seeds positive | junk at matched false auto-reject | PR-AUC junk (seeds positive) |")
    w("|---|---|---|---|---|---|---|")
    for key in sorted(R["lanes"]):
        for name, v in R["lanes"][key].items():
            w("| %s | %s | %s | %s | %d/%d | %s pp | %s (%d/%d) |" % (
                key.replace("|", ", "), name, f(v["d_auc"], 4, True), f(v["d_auc_min"], 4, True), v["d_auc_n_pos"],
                v["n_seeds"], f(v["d_junk"], 1, True), f(v["d_ap_junk"], 4, True), v["d_ap_junk_n_pos"], v["n_seeds"]))
    w("")
    w("## G1 detail: thresholds chosen without the animal")
    for area, out in R["g1"].items():
        for arm, e in out.items():
            a = e["view_A"]
            w("")
            w("**%s %s**, animals held out: %.1f of %d kept (%s%%), junk caught %s%% of %d"
              % (area, arm, a["miss_mean"], a["kept"], f(a["far"], 2), f(a["junk_caught"], 1), a["junk"]))
            w("")
            w("| animal | threshold | fully reviewed sessions | kept | missed (mean / worst seed) | junk caught |")
            w("|---|---|---|---|---|---|")
            for d in a["detail"]:
                w("| %s | %s | %d | %d | %.1f / %.0f | %s |" % (
                    d["animal"], d["T"] if d["T"] is not None else "none", d["sessions"], d["kept"], d["miss_mean"],
                    d["miss_worst"], ("%.1f%% of %d" % (100.0 * d["junk_hit_mean"] / d["junk"], d["junk"])) if d["junk"] else "-"))
    w("")
    w("## Reviewed AUC by group (mean over seeds)")
    for key in sorted(R["groups"]):
        tab = R["groups"][key]
        arms = [a for a in MAIN_ARMS if any(a in r for r in tab.values())]
        if not arms:
            continue
        w("")
        w("**%s**" % key.replace("|", ", "))
        w("")
        w("| group | sessions (fully reviewed) | kept | " + " | ".join(arms) + " |")
        w("|---|---|---|" + "---|" * len(arms))
        for g, r in tab.items():
            w("| %s | %d (%d) | %d | %s |" % (g, r["n_sessions"], r["n_fully_reviewed_sessions"], r["n_pos"],
                                           " | ".join(f(r.get(a)) for a in arms)))
    lc = R["followup"].get("learning_curve_cohort5_fully_reviewed", {})
    if lc:
        w("")
        w("## Two-point learning curve (cohort 5, fully reviewed sessions, reviewed AUC)")
        w("")
        w("| arm | trained on the September pool | trained on today's pool, animal held out | gain | kept |")
        w("|---|---|---|---|---|")
        for arm, e in lc.items():
            w("| %s | %s | %s | %s | %d |" % (arm, f(e["auc_sept_models"]), f(e["auc_today_models_animal_held_out"]),
                                            f(e["gain"], 4, True), e["n_pos"]))
    tr = R["followup"].get("trigger")
    if tr:
        w("")
        w("## Follow-up trigger (README): %s" % ("FIRED" if tr["fired"] else "not fired"))
        w("")
        w("- signal 1, the CNN alone is below T0 on a fully reviewed block (view S): **%s** -- %s"
          % (tr["signal_1_cnn_alone_below_T0"],
             "; ".join("%s %s [%s, %s] (%d kept)" % (k, f(v["d_auc"], 4, True), f(v["d_auc_lo"], 4, True),
                                                    f(v["d_auc_hi"], 4, True), v["n_pos"])
                       for k, v in tr["cnn_alone_vs_T0_fully_reviewed_view_S"].items())))
        w("- signal 2, G2 fails on vCA1 or G1 fails for every arm: **%s**"
          % tr["signal_2_g2_vCA1_fails_or_g1_fails_for_every_arm"])
        w("- signal 3, the CNN gains no more than XGBoost from the data added since September: **%s**"
          % tr["signal_3_cnn_gains_no_more_than_xgboost_from_new_data"])
        w("")
        w("The CNN's 60 worst errors of each kind per area (fully reviewed sessions, view S) are in "
          "`results/tables/cnn_worst_errors.csv`.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--scores-dir", default=str(gm.SCORES))
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    R, pools, man = evaluate(a.scores_dir, a.boot)
    out_dir = Path(a.out_dir) if a.out_dir else None
    tab_dir = (out_dir if out_dir else gm.RESULTS / "tables")
    tab_dir.mkdir(parents=True, exist_ok=True)
    worst = R["followup"].pop("cnn_worst_errors", [])
    (tab_dir / "eval.json").write_text(json.dumps(R, indent=1, default=float), encoding="ascii")
    if worst:
        cols = list(worst[0].keys())
        lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in worst]
        (tab_dir / "cnn_worst_errors.csv").write_text("\n".join(lines) + "\n", encoding="ascii")
    md = render(R, pools, man)
    (out_dir / "RESULTS_TABLES.md" if out_dir else HERE / "RESULTS_TABLES.md").write_text(md, encoding="ascii")
    print(md)


if __name__ == "__main__":
    main()
