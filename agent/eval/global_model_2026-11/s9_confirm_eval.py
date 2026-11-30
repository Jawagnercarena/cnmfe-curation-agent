"""
s9_confirm_eval.py -- the evaluation of the prospective 3odor confirmation,
as CONFIRM_3ODOR.md defines it.  Written 2026-11-30, before any of the 64
sessions had a label; its sha256 is sealed in
results/confirm_3odor/manifest_eval.json and `run` refuses when the file has
changed since.

Rows: the review-set candidates of the counted sessions.  Kept = label 1;
junk = label 0 that is not a duplicate delete.  Policies, on the frozen scores
stored by s8_confirm.py:
    X(t)  frozen XGBoost < t
    B(t)  frozen XGBoost < base threshold (0.02)  or  frozen blend < t
Extra miss rate = kept among the rows a policy rejects / all kept; extra junk
likewise.  Q1 (safety): extra miss rate at the frozen threshold <= 0.60%.
Q2 (gain): junk at the 0.60% extra-miss budget, each arm at its own largest
threshold in 0.001 steps (s7_budget_posthoc.at_budget), B minus X, >= +3.0 pp
with a 90% session-bootstrap interval (s5_eval.boot_weights, thresholds
re-chosen in every resample) that excludes zero.

Sub-commands (valence python: the trainer's label loader):
  seal-eval      write manifest_eval.json with this file's hash (write-once)
  status         counts only: which of the 64 sessions count now, and why the
                 others do not.  Computes no endpoint.
  run --go       THE scoring.  Refused unless this file is sealed and unchanged,
                 at least 48 sessions count, and no labelled session is unscored.
                 Writes CONFIRM_3ODOR_RESULTS.md and results/confirm_3odor/eval.json
                 (write-once).  With --addendum, after that first scoring:
                 CONFIRM_3ODOR_ADDENDUM_<date>.md and eval_addendum_<date>.json.

Reads the local data root (labels.mat and what the trainer's loader reads,
candidate_features.npz, agent_run.log, labels_provenance.txt), the frozen
scores and manifests.  Writes only the files named above (or into --out-dir).
No server path is read or written.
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
import s7_budget_posthoc as bp  # noqa: E402

AREA, TASK = "vCA1", "3odor"
BUDGET = 0.60                    # % of kept cells (CONFIRM_3ODOR.md)
GAIN_MIN = 3.0                   # pp of junk
MIN_COUNTED = 48
N_BOOT, BOOT_SEED = 1000, 17
X_ALSO = (0.03,)                 # reported beside the frozen threshold
B_ALSO = (0.07, 0.09, 0.10)
CAUTION_MISSES, CAUTION_RATE = 3, 1.0
PROTOCOL = HERE / "CONFIRM_3ODOR.md"


def log(msg=""):
    print("[%s] %s" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), msg), flush=True)


def write_once(path: Path, text: str):
    if path.exists():
        raise SystemExit("REFUSED: %s exists (nothing is overwritten)" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="ascii")
    tmp.rename(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="ascii"))


# ---------------------------------------------------------------------------
# Collecting the rows
# ---------------------------------------------------------------------------

def trainer_loader():
    """Labels the way the trainer and s0_freeze.py read them: full label vector,
    reviewed mask, duplicate deletes.  Returns a dict or a reason string."""
    tc = gm.trainer()

    def load(sd: Path):
        notes = []
        saved = tc.log
        tc.log = notes.append
        try:
            res = tc.load_prospective_session(sd)
            if res is None:
                return "labels do not load (%s)" % (str(notes[-1]).strip() if notes else "the trainer's loader refused")
            y = np.asarray(res[1])
            if not np.isin(y, (0, 1)).all():
                return "label values outside {0,1}"
            y = y.astype(int)
            dup = np.asarray(tc._agent_duplicate_mask(sd, len(y), write_cache=False)[0], dtype=bool) & (y == 0)
            rev = np.asarray(tc._reviewed_mask(sd, len(y)), dtype=bool)
        finally:
            tc.log = saved
        return {"y": y, "rev": rev, "dup": dup}
    return load


def collect(conf: Path, task_root: Path, excluded_root: Path, loader, animal_of):
    """Every listed session: counted (with its rows) or left out with the reason."""
    man = read_json(conf / "manifest.json")
    names = [ln.strip() for ln in (conf / "sessions.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
    cols = {k: [] for k in ("sess", "y", "dup", "xgb", "cnn")}
    sessions, left = [], []
    for name in names:
        sd = task_root / name
        if not sd.is_dir():
            left.append((name, "retired" if (excluded_root / name).is_dir() else "not run yet"))
            continue
        cf = sd / "candidate_features.npz"
        if not cf.exists():
            left.append((name, "not curated"))
            continue
        if not (sd / "labels.mat").exists():
            left.append((name, "no labels yet"))
            continue
        sha = gm.sha256_file(cf)
        sp = conf / "scores" / ("%s__%s.npz" % (name, sha[:8]))
        if not sp.exists():
            other = sorted((conf / "scores").glob(name + "__*.npz"))
            left.append((name, "re-run or re-curated after it was scored" if other else "NEVER SCORED"))
            continue
        sj = read_json(sp.with_suffix(".json"))
        if sj["xgb_sha256"] != man["xgb_sha256"] or sj["cnn_sha256"] != man["cnn_sha256"]:
            left.append((name, "scored with other models than the sealed ones"))
            continue
        if gm.sha256_file(sp) != sj["scores_sha256"]:
            left.append((name, "score file does not have its recorded hash"))
            continue
        lab = loader(sd)
        if isinstance(lab, str):
            left.append((name, lab))
            continue
        with np.load(sp, allow_pickle=False) as z:
            xgb, cnn, ridx = z["xgb"], z["cnn"], z["review_idx"].astype(np.int64)
            n_cand = int(z["n_candidates"].flat[0])
        if len(lab["y"]) != n_cand or not np.array_equal(np.where(lab["rev"])[0], ridx):
            left.append((name, "labels do not match the scored review set"))
            continue
        si = len(sessions)
        prov = gm._provenance(sd)[0]
        mc = gm._min_corr(sd)
        sessions.append({"name": name, "animal": animal_of(name) or "?", "reviewer": prov or "?",
                         "min_corr": float(mc), "n_rows": int(len(ridx)), "n_kept": int(lab["y"][ridx].sum()),
                         "curation_equals_frozen_xgb": bool(sj["curation_equals_frozen_xgb"]),
                         "labels_present_at_scoring": bool(sj["labels_present_at_scoring"])})
        cols["sess"].append(np.full(len(ridx), si, dtype=np.int64))
        cols["y"].append(lab["y"][ridx])
        cols["dup"].append(lab["dup"][ridx])
        cols["xgb"].append(xgb[ridx])
        cols["cnn"].append(cnn[ridx])
    tab = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    tab["sess"] = tab["sess"].astype(np.int64)
    tab["y"] = tab["y"].astype(int)
    tab["dup"] = tab["dup"].astype(bool)
    return tab, sessions, left, names, man


# ---------------------------------------------------------------------------
# The analysis (pure: arrays in, numbers out)
# ---------------------------------------------------------------------------

def blend_of(xgb, cnn):
    return np.where(np.isnan(cnn), xgb, 0.5 * xgb + 0.5 * cnn)


def reject(policy, t, xgb, blend, base_t):
    return (xgb < t) if policy == "X" else ((xgb < base_t) | (blend < t))


def fixed_point(policy, t, tab, base_t, rows):
    kept = rows & (tab["y"] == 1)
    junk = rows & (tab["y"] == 0) & ~tab["dup"]
    rj = reject(policy, t, tab["xgb"], blend_of(tab["xgb"], tab["cnn"]), base_t)
    k, n = int((rj & kept).sum()), int(kept.sum())
    j, nj = int((rj & junk).sum()), int(junk.sum())
    return {"policy": policy, "threshold": float(t), "missed": k, "kept": n,
            "miss_rate": 100.0 * k / n if n else float("nan"), "miss_bound95": gm.binom_upper(k, n),
            "junk_removed": j, "junk": nj, "junk_rate": 100.0 * j / nj if nj else float("nan"),
            "rows_rejected": int((rj & rows & ~tab["dup"]).sum())}


def budget_score(policy, xgb, blend, base_t):
    """A score whose '< t' is the policy's rejection."""
    return xgb if policy == "X" else np.where(xgb < base_t, 0.0, blend)


def analyse(tab, sessions, t_X, t_B, base_t, rows=None, n_boot=N_BOOT, seed=BOOT_SEED):
    from sklearn.metrics import roc_auc_score
    n = len(tab["y"])
    rows = np.ones(n, dtype=bool) if rows is None else rows
    xgb, blend = tab["xgb"], blend_of(tab["xgb"], tab["cnn"])
    m = rows & ~tab["dup"]
    y = tab["y"]
    kept, junk = m & (y == 1), m & (y == 0)
    R = {"n_sessions": int(len(np.unique(tab["sess"][rows]))), "n_rows": int(m.sum()), "n_kept": int(kept.sum()),
         "n_junk": int(junk.sum()), "n_duplicate_deletes": int((rows & tab["dup"]).sum()),
         "n_rows_without_cnn": int((m & np.isnan(tab["cnn"])).sum()),
         "t_X": float(t_X), "t_B": float(t_B), "base_threshold": float(base_t), "budget": BUDGET}
    if R["n_kept"] == 0 or R["n_junk"] == 0:
        R["empty"] = True
        return R
    R["points"] = ([fixed_point("X", t, tab, base_t, rows) for t in sorted(set((t_X,) + X_ALSO))] +
                   [fixed_point("B", t, tab, base_t, rows) for t in sorted(set((t_B,) + B_ALSO))])
    q1 = {}
    for pol, t in (("X", t_X), ("B", t_B)):
        p = fixed_point(pol, t, tab, base_t, rows)
        rj = reject(pol, t, xgb, blend, base_t)
        per = []
        for an in sorted({s["animal"] for s in sessions}):
            sm = np.isin(tab["sess"], [i for i, s in enumerate(sessions) if s["animal"] == an])
            ka, kk = int((kept & sm).sum()), int((rj & kept & sm).sum())
            if (rows & sm).any():
                rate = 100.0 * kk / ka if ka else float("nan")
                per.append({"animal": an, "missed": kk, "kept": ka, "miss_rate": rate,
                            "caution": bool(kk >= CAUTION_MISSES and ka > 0 and rate > CAUTION_RATE)})
        p["per_animal"] = per
        p["pass"] = bool(p["miss_rate"] <= BUDGET + 1e-9)
        q1[pol] = p
    R["q1"] = q1

    # Q2: junk at the extra-miss budget, each arm at its own largest threshold within it
    pr = {pol: ev.prep(budget_score(pol, xgb, blend, base_t)[None, :], y, m) for pol in ("X", "B")}
    W1 = np.ones((1, int(m.sum())))
    q2 = {}
    for pol in ("X", "B"):
        jn, fn, th = bp.at_budget(pr[pol], W1, BUDGET)
        q2[pol] = {"junk_rate": float(jn[0, 0]), "miss_rate": float(fn[0, 0]), "threshold": float(th[0, 0])}
    q2["d_junk"] = q2["B"]["junk_rate"] - q2["X"]["junk_rate"]
    q2["d_junk_lo"] = q2["d_junk_hi"] = float("nan")
    fx = {"d_junk": q1["B"]["junk_rate"] - q1["X"]["junk_rate"], "d_miss": q1["B"]["miss_rate"] - q1["X"]["miss_rate"],
          "d_junk_lo": float("nan"), "d_junk_hi": float("nan")}
    if n_boot > 0 and R["n_sessions"] >= 5:
        Wf = ev.boot_weights({"sess_cv": tab["sess"]}, m, n_boot, seed)
        WB = Wf[:, m]
        d = bp.at_budget(pr["B"], WB, BUDGET)[0][:, 0] - bp.at_budget(pr["X"], WB, BUDGET)[0][:, 0]
        d = d[np.isfinite(d)]
        if len(d):
            q2["d_junk_lo"], q2["d_junk_hi"] = [float(v) for v in np.percentile(d, [5, 95])]
        q2["n_boot"] = int(n_boot)
        jw = (Wf * junk).sum(axis=1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            dj = 100.0 * ((Wf * (reject("B", t_B, xgb, blend, base_t) & junk)).sum(axis=1) -
                          (Wf * (reject("X", t_X, xgb, blend, base_t) & junk)).sum(axis=1)) / jw
        dj = dj[np.isfinite(dj)]
        if len(dj):
            fx["d_junk_lo"], fx["d_junk_hi"] = [float(v) for v in np.percentile(dj, [5, 95])]
    q2["pass"] = bool(q2["d_junk"] >= GAIN_MIN - 1e-9 and np.isfinite(q2["d_junk_lo"]) and q2["d_junk_lo"] > 0)
    R["q2"], R["at_frozen_thresholds"] = q2, fx

    if q1["B"]["pass"] and q2["pass"]:
        R["outcome"], R["implement"] = "BLEND CONFIRMED", "blend as a second stage for vCA1 at %.2f" % t_B
    else:
        tail = ("THRESHOLD ONLY", "raise the vCA1 XGBoost threshold to %.2f, no blend" % t_X) if q1["X"]["pass"] \
            else ("STAY", "keep %.2f, no blend" % base_t)
        if q2["pass"]:
            R["outcome"] = "RANKS BETTER, THRESHOLD DID NOT HOLD; then " + tail[0]
            R["implement"] = "no blend from this check; " + tail[1]
        else:
            R["outcome"], R["implement"] = tail

    auc = {}
    for nm, s in (("XGBoost", xgb), ("CNN", tab["cnn"]), ("blend", blend)):
        ok = m & ~np.isnan(s)
        if len(np.unique(y[ok])) == 2:
            auc[nm] = {"n_rows": int(ok.sum()), "roc_auc": float(roc_auc_score(y[ok], s[ok])),
                       "pr_auc_junk": ev.ap_junk(y[ok], s[ok]), "junk_share": float((y[ok] == 0).mean())}
    R["auc"] = auc
    return R


def splits(tab, sessions, t_X, t_B, base_t):
    out = {}
    keys = {"animal": lambda s: s["animal"], "reviewer": lambda s: s["reviewer"],
            "seeding": lambda s: ("unknown" if not np.isfinite(s["min_corr"]) else
                                  ("0.70 or above" if s["min_corr"] >= 0.70 - 1e-9 else "below 0.70"))}
    for kind, fn in keys.items():
        g = {}
        for lab in sorted({fn(s) for s in sessions}):
            idx = [i for i, s in enumerate(sessions) if fn(s) == lab]
            rows = np.isin(tab["sess"], idx)
            g[lab] = {"n_sessions": len(idx), "X": fixed_point("X", t_X, tab, base_t, rows),
                      "B": fixed_point("B", t_B, tab, base_t, rows)}
        out[kind] = g
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def f(x, nd=2, plus=False):
    if x is None or not np.isfinite(x):
        return "n/a"
    return ("%+.*f" if plus else "%.*f") % (nd, x)


def render(R, title):
    L = []
    w = L.append
    A, S = R["all"], R["sensitivity"]
    w("# %s" % title)
    w("")
    w("Generated %s by `s9_confirm_eval.py` (sha256 %s, sealed %s). Protocol `CONFIRM_3ODOR.md`: sha256 at its seal "
      "%s; now %s%s." % (R["created"], R["s9_sha256"][:12], R["s9_sealed"], R["protocol_sha256_sealed"][:12],
                         R["protocol_sha256_now"][:12],
                         "" if R["protocol_sha256_sealed"] == R["protocol_sha256_now"]
                         else " -- CHANGED SINCE THE SEAL, see its Amendments"))
    w("")
    w("Sessions: %d listed, **%d counted**, %d left out. Rows: %d review-set candidates (%d kept, %d junk; %d duplicate "
      "deletes left out; %d rows without a CNN input use the XGBoost score). %d of the counted sessions were scored "
      "before their labels existed; %d were curated by the frozen XGBoost itself."
      % (R["n_listed"], A["n_sessions"], len(R["left_out"]), A["n_rows"], A["n_kept"], A["n_junk"],
         A["n_duplicate_deletes"], A["n_rows_without_cnn"], R["n_scored_before_labels"], R["n_curation_equals"]))
    if R["left_out"]:
        by = {}
        for _n, why in R["left_out"]:
            by[why] = by.get(why, 0) + 1
        w("")
        w("Left out: " + "; ".join("%d %s" % (c, k) for k, c in sorted(by.items())) + ".")
    w("")
    w("## Outcome: %s" % A["outcome"])
    w("")
    w("Implement, by the protocol's table (the decision stays the user's): %s." % A["implement"])
    w("")
    q1, q2 = A["q1"], A["q2"]
    for pol, lab in (("B", "blend stage, XGBoost %.2f + blend < %.2f" % (A["base_threshold"], A["t_B"])),
                     ("X", "XGBoost alone < %.2f" % A["t_X"])):
        p = q1[pol]
        w("- **Q1 safety, %s: %s** -- %d of %d kept cells lost in addition = %s%% (budget %.2f%%; one-sided 95%% bound "
          "%s%%); junk removed in addition %d of %d = %s%%"
          % (lab, "PASS" if p["pass"] else "FAIL", p["missed"], p["kept"], f(p["miss_rate"]), A["budget"],
             f(p["miss_bound95"]), p["junk_removed"], p["junk"], f(p["junk_rate"], 1)))
        for a in p["per_animal"]:
            if a["caution"]:
                w("    - CAUTION %s: %d of %d kept cells = %s%%" % (a["animal"], a["missed"], a["kept"],
                                                                  f(a["miss_rate"])))
    w("- **Q2 gain: %s** -- junk at the %.2f%% extra-miss budget: blend stage %s%% (threshold %.3f) against XGBoost "
      "%s%% (threshold %.3f) = %s pp [90%% %s, %s]; needs at least +%.1f pp and an interval above zero"
      % ("PASS" if q2["pass"] else "FAIL", A["budget"], f(q2["B"]["junk_rate"], 1), q2["B"]["threshold"],
         f(q2["X"]["junk_rate"], 1), q2["X"]["threshold"], f(q2["d_junk"], 1, True), f(q2["d_junk_lo"], 1, True),
         f(q2["d_junk_hi"], 1, True), GAIN_MIN))
    fx = A["at_frozen_thresholds"]
    w("- Reported: at the frozen thresholds the blend stage removes %s pp more junk than XGBoost alone [90%% %s, %s] "
      "and loses %s pp more kept cells." % (f(fx["d_junk"], 1, True), f(fx["d_junk_lo"], 1, True),
                                           f(fx["d_junk_hi"], 1, True), f(fx["d_miss"], 2, True)))
    w("")
    w("## Operating points (extra over today's %.2f; reported)" % A["base_threshold"])
    w("")
    w("| policy | threshold | kept cells lost | rate | 95% bound | junk removed | rate |")
    w("|---|---|---|---|---|---|---|")
    for p in A["points"]:
        frozen = (p["policy"] == "X" and abs(p["threshold"] - A["t_X"]) < 1e-9) or \
                 (p["policy"] == "B" and abs(p["threshold"] - A["t_B"]) < 1e-9)
        w("| %s | %.2f%s | %d of %d | %s%% | %s%% | %d of %d | %s%% |"
          % ("XGBoost alone" if p["policy"] == "X" else "blend stage", p["threshold"], " (frozen)" if frozen else "",
             p["missed"], p["kept"], f(p["miss_rate"]), f(p["miss_bound95"]), p["junk_removed"], p["junk"],
             f(p["junk_rate"], 1)))
    w("")
    w("## Kept cells lost per animal, at the frozen thresholds")
    w("")
    w("| animal | kept | XGBoost alone | blend stage |")
    w("|---|---|---|---|")
    bx = {a["animal"]: a for a in q1["X"]["per_animal"]}
    for a in q1["B"]["per_animal"]:
        x = bx[a["animal"]]
        w("| %s | %d | %d = %s%%%s | %d = %s%%%s |" % (a["animal"], a["kept"], x["missed"], f(x["miss_rate"]),
                                                    " CAUTION" if x["caution"] else "", a["missed"],
                                                    f(a["miss_rate"]), " CAUTION" if a["caution"] else ""))
    for kind, title2 in (("seeding", "seeding level"), ("reviewer", "reviewer")):
        w("")
        w("## By %s (frozen thresholds; reported)" % title2)
        w("")
        w("| group | sessions | kept | XGBoost alone: lost / junk removed | blend stage: lost / junk removed |")
        w("|---|---|---|---|---|")
        for lab, g in R["splits"][kind].items():
            w("| %s | %d | %d | %d = %s%% / %s%% | %d = %s%% / %s%% |"
              % (lab, g["n_sessions"], g["X"]["kept"], g["X"]["missed"], f(g["X"]["miss_rate"]),
                 f(g["X"]["junk_rate"], 1), g["B"]["missed"], f(g["B"]["miss_rate"]), f(g["B"]["junk_rate"], 1)))
    w("")
    w("## Ranking on the rows (reported)")
    w("")
    w("| score | rows | ROC-AUC | PR-AUC junk | junk share |")
    w("|---|---|---|---|---|")
    for nm, a in A["auc"].items():
        w("| %s | %d | %.4f | %.4f | %.3f |" % (nm, a["n_rows"], a["roc_auc"], a["pr_auc_junk"], a["junk_share"]))
    w("")
    w("The rows are what a 0.02 curation shows, so these values are not comparable with `RESULTS.md`.")
    w("")
    w("## Sensitivity: only the sessions curated by the frozen XGBoost (%d sessions, %d kept; reported)"
      % (S["n_sessions"], S["n_kept"]))
    w("")
    if S.get("empty"):
        w("No such session with kept cells and junk.")
    else:
        w("Outcome there: %s. Q1 blend stage %s%% (%s), XGBoost alone %s%% (%s); Q2 %s pp [90%% %s, %s] (%s)."
          % (S["outcome"], f(S["q1"]["B"]["miss_rate"]), "pass" if S["q1"]["B"]["pass"] else "fail",
             f(S["q1"]["X"]["miss_rate"]), "pass" if S["q1"]["X"]["pass"] else "fail",
             f(S["q2"]["d_junk"], 1, True), f(S["q2"]["d_junk_lo"], 1, True), f(S["q2"]["d_junk_hi"], 1, True),
             "pass" if S["q2"]["pass"] else "fail"))
    if R["left_out"]:
        w("")
        w("## Sessions left out")
        w("")
        for n_, why in R["left_out"]:
            w("- %s: %s" % (n_, why))
    return "\n".join(L) + "\n"


def evaluate(tab, sessions, left, names, man, s9_sha, sealed, n_boot=N_BOOT):
    t_X, t_B, base_t = float(man["frozen"]["t_X"]), float(man["frozen"]["t_B"]), float(man["xgb_threshold"])
    eq = np.isin(tab["sess"], [i for i, s in enumerate(sessions) if s["curation_equals_frozen_xgb"]])
    return {"created": dt.datetime.now().isoformat(timespec="seconds"), "s9_sha256": s9_sha, "s9_sealed": sealed,
            "protocol_sha256_sealed": man["protocol_sha256"], "protocol_sha256_now": gm.sha256_file(PROTOCOL),
            "n_listed": len(names), "left_out": [list(x) for x in left], "sessions": sessions,
            "n_scored_before_labels": int(sum(not s["labels_present_at_scoring"] for s in sessions)),
            "n_curation_equals": int(sum(s["curation_equals_frozen_xgb"] for s in sessions)),
            "all": analyse(tab, sessions, t_X, t_B, base_t, n_boot=n_boot),
            "sensitivity": analyse(tab, sessions, t_X, t_B, base_t, rows=eq, n_boot=n_boot),
            "splits": splits(tab, sessions, t_X, t_B, base_t)}


# ---------------------------------------------------------------------------

def real_collect(conf: Path):
    rt = gm.rtlib()
    return collect(conf, rt.DATA_ROOT[AREA] / TASK, rt.DATA_ROOT[AREA] / ".excluded" / TASK, trainer_loader(),
                   lambda n: rt.animal_of(AREA, n))


def sealed_hash(conf: Path):
    p = conf / "manifest_eval.json"
    if not p.exists():
        raise SystemExit("REFUSED: no %s (run seal-eval first)" % p)
    j = read_json(p)
    now = gm.sha256_file(HERE / "s9_confirm_eval.py")
    if j["s9_confirm_eval_sha256"] != now:
        raise SystemExit("REFUSED: s9_confirm_eval.py has changed since it was sealed (%s)" % j["sealed"])
    changed = [n for n in ("s7_budget_posthoc", "s5_eval", "gm_lib")
               if j[n + "_sha256"] != gm.sha256_file(HERE / (n + ".py"))]
    if changed:
        raise SystemExit("REFUSED: changed since the seal (%s): %s.py -- the evaluation imports them"
                         % (j["sealed"], ".py, ".join(changed)))
    return now, j["sealed"]


def do_seal(conf: Path):
    rt = gm.rtlib()
    names = [ln.strip() for ln in (conf / "sessions.txt").read_text(encoding="ascii").splitlines() if ln.strip()]
    n_lab = sum(1 for n in names if (rt.DATA_ROOT[AREA] / TASK / n / "labels.mat").exists())
    man = read_json(conf / "manifest.json")
    j = {"sealed": dt.datetime.now().isoformat(timespec="seconds"),
         "s9_confirm_eval_sha256": gm.sha256_file(HERE / "s9_confirm_eval.py"),
         "s7_budget_posthoc_sha256": gm.sha256_file(HERE / "s7_budget_posthoc.py"),
         "s5_eval_sha256": gm.sha256_file(HERE / "s5_eval.py"), "gm_lib_sha256": gm.sha256_file(HERE / "gm_lib.py"),
         "protocol_sha256_in_manifest": man["protocol_sha256"], "protocol_sha256_now": gm.sha256_file(PROTOCOL),
         "listed_sessions_with_labels_at_seal": int(n_lab), "budget": BUDGET, "gain_min": GAIN_MIN,
         "min_counted": MIN_COUNTED, "n_boot": N_BOOT, "boot_seed": BOOT_SEED}
    write_once(conf / "manifest_eval.json", json.dumps(j, indent=1) + "\n")
    log("sealed s9_confirm_eval.py %s; listed sessions with labels now: %d"
        % (j["s9_confirm_eval_sha256"][:12], n_lab))


def do_status(conf: Path):
    tab, sessions, left, names, _man = real_collect(conf)
    by = {}
    for _n, why in left:
        by[why] = by.get(why, 0) + 1
    print("listed %d | counted %d (needs %d) | left out %d" % (len(names), len(sessions), MIN_COUNTED, len(left)))
    for why, c in sorted(by.items()):
        print("   %3d  %s" % (c, why))
    print("counted rows: %d review-set candidates in %d sessions (no endpoint is computed by this command)"
          % (len(tab["y"]), len(sessions)))


def do_run(conf: Path, go: bool, addendum: bool, out_dir, n_boot: int):
    if not go:
        raise SystemExit("REFUSED: this is the one scoring of CONFIRM_3ODOR.md; call it with --go when the user asks")
    s9_sha, sealed = sealed_hash(conf)
    od = Path(out_dir) if out_dir else None
    main_md = (od or HERE) / "CONFIRM_3ODOR_RESULTS.md"
    main_js = (od or conf) / "eval.json"
    if addendum:
        if not main_md.exists():
            raise SystemExit("REFUSED: no first scoring yet (%s)" % main_md)
        day = dt.date.today().isoformat()
        md_p, js_p = (od or HERE) / ("CONFIRM_3ODOR_ADDENDUM_%s.md" % day), (od or conf) / ("eval_addendum_%s.json" % day)
        title = "Prospective 3odor confirmation -- addendum %s (all sessions counted by then)" % day
    else:
        md_p, js_p, title = main_md, main_js, "Prospective 3odor confirmation -- results"
    for p in (md_p, js_p):
        if p.exists():
            raise SystemExit("REFUSED: %s exists (the scoring is done once; later arrivals: --addendum)" % p)
    tab, sessions, left, names, man = real_collect(conf)
    never = [n for n, why in left if why == "NEVER SCORED"]
    if never:
        raise SystemExit("REFUSED: %d labelled session(s) have no frozen scores; run s8_confirm.py score first: %s"
                         % (len(never), never[:5]))
    if len(sessions) < MIN_COUNTED:
        raise SystemExit("REFUSED: %d sessions count, the protocol needs %d" % (len(sessions), MIN_COUNTED))
    R = evaluate(tab, sessions, left, names, man, s9_sha, sealed, n_boot)
    write_once(js_p, json.dumps(R, indent=1, default=float) + "\n")
    md = render(R, title)
    write_once(md_p, md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seal-eval", "status", "run"])
    ap.add_argument("--conf-dir", default=str(gm.RESULTS / "confirm_3odor"))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--addendum", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    conf = Path(a.conf_dir)
    if a.cmd == "seal-eval":
        do_seal(conf)
    elif a.cmd == "status":
        do_status(conf)
    else:
        do_run(conf, a.go, a.addendum, a.out_dir, a.boot)


if __name__ == "__main__":
    main()
