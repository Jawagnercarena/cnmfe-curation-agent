"""
gm_lib.py -- shared code of the global-model validation (README.md is the
pre-registration; read it first).

Nothing in this module writes.  The pool is read from disk once by
s0_freeze.py (read_live) and from the frozen npz afterwards (load_pool), so a
later ingest or retrain cannot move the rows under a contender.

Protocol = the deployed fit (train_classifier._agent_pool_eval), generalised
over areas and over the views S / A / P / X:
  * testable agent sessions (>= MIN_POS kept) are split; untestable agent
    sessions and every bootstrap session are training-only ("fixed" rows);
  * training block order = [agent train rows, untestable agent rows,
    bootstrap rows], the trainer's order (row order matters for xgboost);
  * agent weight = the area's override, else max(sqrt(bootstrap rows / agent
    rows in the fit), 4.0); duplicate deletes weight 0; bootstrap rows at
    their stored weight;
  * StandardScaler fit on the training block, weight-0 rows included.

Thread pinning is the caller's job (set OMP_NUM_THREADS before numpy is
imported, see pin_threads_early in the s*.py scripts) plus n_jobs here.
"""
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[1]
RT_DIR = AGENT / "eval" / "bootstrap_redteam_2026-08"
BAKEOFF = AGENT / "eval" / "algo_bakeoff_2026-09"
RESULTS = HERE / "results"
FREEZE = RESULTS / "freeze"
SCORES = RESULTS / "scores"

AREAS = ("BLA", "vCA1", "DG_AL")
GATED = ("BLA", "vCA1")
CONFIG_MODULE = {"BLA": "config", "vCA1": "config_vCA1", "DG_AL": "config_DG_AL"}
SEEDS = [42, 1, 7, 13, 100, 2024, 31337, 9]      # == rt_lib.SEEDS (asserted in rtlib())
GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12]
MIN_POS = 5
MIN_AGENT_WEIGHT = 4.0
N_SPLITS = 5
COHORT5 = ("pnb99", "pnb102", "pnb104", "pnb105", "pnb106", "pnb109")
SEPT_POOL = {"BLA": BAKEOFF / "results" / "pool_BLA.json",
             "vCA1": BAKEOFF / "results_0919" / "pool_vCA1.json",
             "DG_AL": BAKEOFF / "results" / "pool_DG_AL.json"}
VIEWS = ("S", "A", "P", "X")


# ---------------------------------------------------------------------------
# Lazy imports (the CNN scripts load the frozen pool without the trainer)
# ---------------------------------------------------------------------------

def _path(p: Path):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def rtlib():
    _path(AGENT)
    _path(RT_DIR)
    import rt_lib as rt
    assert list(rt.SEEDS) == SEEDS, "rt_lib.SEEDS changed"
    assert rt.MIN_POS == MIN_POS and rt.MIN_AGENT_WEIGHT == MIN_AGENT_WEIGHT
    return rt


def trainer():
    """train_classifier under its default config.  Only functions that take a
    session directory (or records) are used, so the bound config is irrelevant;
    sessions are walked with rt_lib.labeled_sessions(area) instead of
    find_prospective_sessions(), which reads the bound config."""
    _path(AGENT)
    import train_classifier as tc
    assert tc.AGENT_POOL_MIN_POS == MIN_POS and tc.MIN_AGENT_WEIGHT == MIN_AGENT_WEIGHT
    return tc


def area_override(area: str):
    import importlib
    _path(AGENT)
    v = getattr(importlib.import_module(CONFIG_MODULE[area]), "AGENT_WEIGHT_OVERRIDE", None)
    return None if v is None else float(v)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def plane_of(name: str, animal: str, date: str) -> str:
    """Recording plane: date | animal | depth tokens | plane letter.  The
    averaged and the non-averaged copy of one DG_AL recording share it."""
    depths = "-".join(t for t in name.split("-") if re.fullmatch(r"\d+um", t))
    last = name.split("-")[-1]
    letter = last[-1] if last[-1:].isalpha() else ""
    return "%s|%s|%s|%s" % (date, animal, depths, letter)


def prep_of(area: str, animal: str) -> str:
    if area != "vCA1":
        return area
    m = re.fullmatch(r"pnb(\d+)", animal)
    return "retro" if (m and int(m.group(1)) >= 97) else "old"


def _provenance(sd: Path):
    p = sd / "labels_provenance.txt"
    rev, ing = "", ""
    if p.exists():
        t = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"reviewer:\s*(\S+)", t)
        rev = m.group(1) if m else ""
        m = re.search(r"ingested:\s*(\S+)", t)
        ing = m.group(1) if m else ""
    return rev, ing


def _min_corr(sd: Path) -> float:
    p = sd / "agent_run.log"
    if not p.exists():
        return float("nan")
    hits = re.findall(r"Final parameters:.*?'min_corr':\s*([0-9.]+)",
                      p.read_text(encoding="utf-8", errors="replace"))
    return float(hits[-1]) if hits else float("nan")


# ---------------------------------------------------------------------------
# Live read (s0_freeze.py only)
# ---------------------------------------------------------------------------

def read_live(area: str):
    """(records, skipped, warnings) for one area, built with the trainer's own
    functions.  Each record also carries the trainer-format fields that
    train_classifier._agent_pool_eval expects."""
    rt, tc = rtlib(), trainer()
    notes = []
    saved_log = tc.log
    tc.log = notes.append
    recs, skipped = [], []
    try:
        for sd in rt.labeled_sessions(area):
            name = rt.rel(sd)
            res = tc.load_prospective_session(sd)
            if res is None:
                skipped.append(name)
                continue
            X_raw, y_raw = res
            yv = np.asarray(y_raw)
            if not np.isin(yv, (0, 1)).all():
                raise RuntimeError("%s/%s: label values outside {0,1}: %s"
                                   % (area, name, np.unique(yv)))
            y = yv.astype(int)
            n = len(y)
            bs = bool(tc._is_bootstrap_session(sd))
            w = np.ones(n, dtype=float)
            if bs:
                recov = tc._get_bootstrap_recovery(sd)
                if recov is not None and recov < tc.BAD_SESSION_RECOVERY_THRESHOLD:
                    w *= tc.BAD_SESSION_WEIGHT
                w[tc._get_bootstrap_ambiguous_mask(sd, n)] = 0.0
                dup, dup_status = np.zeros(n, dtype=bool), "bootstrap"
            else:
                dup, dup_status = tc._agent_duplicate_mask(sd, n, write_cache=False)
                dup = dup & (y == 0)
            animal = rt.animal_of(area, sd.name) or "?"
            d = rt.date_of(sd.name)
            date = d.isoformat() if d is not None else ""
            reviewer, ingested = _provenance(sd)
            recs.append({
                "name": name, "sd": sd, "X": np.asarray(X_raw, dtype=float), "y": y, "w": w,
                "dup": dup, "dup_status": dup_status, "rev": tc._reviewed_mask(sd, n), "bs": bs,
                "animal": animal, "date": date, "plane": plane_of(sd.name, animal, date),
                "reviewer": reviewer, "ingested": ingested, "min_corr": _min_corr(sd),
                "labels_sha256": sha256_file(sd / "labels.mat"),
                "features_sha256": sha256_file(sd / "candidate_features.npz"),
                # trainer-format view of the same session (for the reproduction gate)
                "trainer": {"X": X_raw, "y": y_raw, "is_bootstrap": bs, "session_dir": sd,
                            "w": w, "dup": dup}})
    finally:
        tc.log = saved_log
    return recs, skipped, [m for m in notes if "[WARN]" in str(m)]


def stack_records(area: str, recs: list, sept_names: dict) -> dict:
    """Row arrays + per-session arrays, ready for np.savez (no pickled objects).
    sept_names: {session name: labels sha256} of the September pool manifest."""
    rt = rtlib()
    S = len(recs)
    out = {
        "X": np.vstack([r["X"] for r in recs]),
        "y": np.concatenate([r["y"] for r in recs]).astype(np.int8),
        "w": np.concatenate([r["w"] for r in recs]),
        "dup": np.concatenate([r["dup"] for r in recs]).astype(bool),
        "rev": np.concatenate([r["rev"] for r in recs]).astype(bool),
        "sess": np.concatenate([[i] * len(r["y"]) for i, r in enumerate(recs)]).astype(np.int32),
        "cand": np.concatenate([np.arange(len(r["y"])) for r in recs]).astype(np.int32),
        "s_name": np.array([r["name"] for r in recs]),
        "s_is_bs": np.array([r["bs"] for r in recs], dtype=bool),
        "s_n_cand": np.array([len(r["y"]) for r in recs], dtype=np.int32),
        "s_animal": np.array([r["animal"] for r in recs]),
        "s_date": np.array([r["date"] for r in recs]),
        "s_plane": np.array([r["plane"] for r in recs]),
        "s_reviewer": np.array([r["reviewer"] for r in recs]),
        "s_ingested": np.array([r["ingested"] for r in recs]),
        "s_min_corr": np.array([r["min_corr"] for r in recs], dtype=float),
        "s_dup_status": np.array([r["dup_status"] for r in recs]),
        "s_labels_sha": np.array([r["labels_sha256"] for r in recs]),
        "s_feat_sha": np.array([r["features_sha256"] for r in recs]),
        "s_in_sept": np.array([sept_names.get(r["name"]) == r["labels_sha256"] for r in recs],
                              dtype=bool),
    }
    ov = area_override(area)
    out["override"] = np.array([np.nan if ov is None else ov])
    if out["X"].shape[1] == 13:
        # 35-column form for the global model: ranks within the session over ALL
        # its candidates, zero-filled v2b, v2_present 0 (how BLA bootstrap rows enter)
        out["X35"] = np.vstack([rt.F.assemble_v2_bootstrap(r["X"]) for r in recs])
    assert S == len(set(out["s_name"].tolist())), "duplicate session names"
    return out


def sept_manifest(area: str) -> dict:
    js = json.loads(SEPT_POOL[area].read_text(encoding="utf-8", errors="replace"))
    return {s["name"]: s["labels_sha256"] for s in js["sessions"]}


# ---------------------------------------------------------------------------
# Frozen pool
# ---------------------------------------------------------------------------

def load_pool(area: str, keep=None, freeze_dir: Path = None) -> dict:
    """The frozen pool of one area with the derived index arrays.
    keep: optional bool mask over sessions; the others are treated as if they
    had never been labelled (used for the September-only pool)."""
    fd = FREEZE if freeze_dir is None else Path(freeze_dir)
    with np.load(fd / ("pool_%s.npz" % area), allow_pickle=False) as z:
        R = {k: z[k] for k in z.files}
    return derive(area, R, keep)


def derive(area: str, R: dict, keep=None) -> dict:
    S = len(R["s_name"])
    keep = np.ones(S, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    assert len(keep) == S
    sess = R["sess"].astype(int)
    assert (np.diff(sess) >= 0).all() and (np.bincount(sess, minlength=S) == R["s_n_cand"]).all(), \
        "rows are not contiguous by session"
    y = R["y"].astype(int)
    n_pos_s = np.bincount(sess, weights=y, minlength=S).astype(int)
    n_unrev_s = np.bincount(sess, weights=(~R["rev"]).astype(float), minlength=S).astype(int)
    ag = ~R["s_is_bs"]
    testable = keep & ag & (n_pos_s >= MIN_POS)
    cv_s = np.where(testable)[0]
    rest_s = np.where(keep & ag & ~testable)[0]
    bs_s = np.where(keep & R["s_is_bs"])[0]
    starts = np.r_[0, np.cumsum(R["s_n_cand"])].astype(int)

    def rows_of(ss):
        return (np.concatenate([np.arange(starts[i], starts[i + 1]) for i in ss])
                if len(ss) else np.zeros(0, dtype=int))

    P = dict(R)
    P["y"] = y
    P["area"] = area
    P["keep"] = keep
    P["width"] = int(R["X"].shape[1])
    if "X35" not in P:
        assert P["width"] == 35, "%s: width %d and no X35" % (area, P["width"])
        P["X35"] = P["X"]
    ov = float(R["override"][0])
    P["override"] = None if np.isnan(ov) else ov
    P["s_n_pos"], P["s_n_unrev"] = n_pos_s, n_unrev_s
    P["s_testable"] = testable
    P["s_censored"] = n_unrev_s > 0
    P["s_prep"] = np.array([prep_of(area, a) for a in R["s_animal"]])
    P["cv_s"], P["rest_s"], P["bs_s"] = cv_s, rest_s, bs_s
    P["cv"] = rows_of(cv_s)
    P["fx"] = np.concatenate([rows_of(rest_s), rows_of(bs_s)])
    P["is_bs_row"] = R["s_is_bs"][sess]
    P["animal_row"] = R["s_animal"][sess]
    P["in_sept_row"] = R["s_in_sept"][sess]
    pos = np.full(S, -1, dtype=int)
    pos[cv_s] = np.arange(len(cv_s))
    P["g"] = pos[sess[P["cv"]]]                      # position of the session in cv_s, per cv row
    if area == "DG_AL":
        _u, inv = np.unique(R["s_plane"][cv_s], return_inverse=True)
        P["g_split"] = inv[P["g"]]                   # recording plane (README, Views)
    else:
        P["g_split"] = P["g"]
    P["an_cv"] = P["animal_row"][P["cv"]]
    P["an_names"], P["an_idx"] = np.unique(P["an_cv"], return_inverse=True)
    # evaluation arrays on the cv rows
    cvr = P["cv"]
    P["y_cv"], P["rev_cv"], P["dup_cv"] = y[cvr], R["rev"][cvr], R["dup"][cvr]
    P["censored_cv"] = P["s_censored"][sess[cvr]]
    P["sess_cv"] = sess[cvr]
    return P


def agent_weight(override, n_bs_rows: int, n_ag_rows: int) -> float:
    """train_classifier._agent_pool_eval's rule (same as rt_lib.fold_agent_weight)."""
    if override is not None:
        return float(override)
    if n_bs_rows > 0 and n_ag_rows > 0:
        return float(max(np.sqrt(n_bs_rows / n_ag_rows), MIN_AGENT_WEIGHT))
    return MIN_AGENT_WEIGHT


def area_block(P: dict, ag_rows, fx_rows):
    """(rows, weights, agent weight) of one area's training block."""
    is_bs = P["is_bs_row"]
    n_bs = int(is_bs[fx_rows].sum())
    n_ag = len(ag_rows) + int((~is_bs[fx_rows]).sum())
    agw = agent_weight(P["override"], n_bs, n_ag)
    rows = np.concatenate([ag_rows, fx_rows]).astype(int)
    w = np.where(is_bs[rows], P["w"][rows], np.where(P["dup"][rows], 0.0, agw))
    return rows, w, agw


def n_folds(P: dict, view: str) -> int:
    if view in ("P", "X"):
        return 1
    groups = P["g_split"] if view == "S" else P["an_idx"]
    return int(min(N_SPLITS, len(np.unique(groups))))


def fixed_split(P: dict, view: str) -> bool:
    """True when the seed cannot change the partition (so it seeds the model)."""
    if view in ("P", "X"):
        return True
    groups = P["g_split"] if view == "S" else P["an_idx"]
    return n_folds(P, view) == len(np.unique(groups))


def area_splits(P: dict, view: str, seed: int) -> list:
    """Splits of one area: list of {"ag": agent train rows, "fx": fixed train
    rows, "te": test rows, "te_pos": their positions in P["cv"]}.
    S / A reproduce _agent_pool_eval's StratifiedGroupKFold call exactly."""
    from sklearn.model_selection import StratifiedGroupKFold
    cvr, fx = P["cv"], P["fx"]
    if view in ("S", "A"):
        groups = P["g_split"] if view == "S" else P["an_idx"]
        skf = StratifiedGroupKFold(n_splits=n_folds(P, view), shuffle=True, random_state=seed)
        out = []
        for tr, te in skf.split(np.zeros((len(cvr), 1)), P["y_cv"], groups):
            if view == "A":
                held = np.unique(P["an_cv"][te])
                mf = ~np.isin(P["animal_row"][fx], held)
            else:
                mf = np.ones(len(fx), dtype=bool)
            out.append({"ag": cvr[tr], "fx": fx[mf], "te": cvr[te], "te_pos": te})
        return out
    if view == "P":
        sept = P["in_sept_row"]
        te_pos = np.where(~sept[cvr])[0]
        return [{"ag": cvr[sept[cvr]], "fx": fx[sept[fx]], "te": cvr[te_pos], "te_pos": te_pos}]
    raise ValueError("area_splits: view %r" % view)


# ---------------------------------------------------------------------------
# Tabular fits
# ---------------------------------------------------------------------------

def fit_predict(X_tr, y_tr, w_tr, X_tes: list, model_seed: int, n_jobs: int) -> list:
    """StandardScaler + the deployed xgboost; weight-0 rows stay in both."""
    from sklearn.preprocessing import StandardScaler
    rt = rtlib()
    sc = StandardScaler().fit(X_tr)
    clf = rt.make_xgb(rt.spw_of(y_tr, w_tr), random_state=model_seed, n_jobs=n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(sc.transform(X_tr), y_tr, sample_weight=w_tr)
        return [clf.predict_proba(sc.transform(X))[:, 1] if len(X) else np.zeros(0) for X in X_tes]


def run_area(P: dict, view: str, seed: int, n_jobs: int, cols=None, model_seed=None) -> np.ndarray:
    """Per-area arm (T0): scores on P["cv"] (nan where the view does not test)."""
    X = P["X"] if cols is None else P["X"][:, cols]
    y = P["y"]
    out = np.full(len(P["cv"]), np.nan)
    ms = model_seed if model_seed is not None else (seed if fixed_split(P, view) else 42)
    for sp in area_splits(P, view, seed):
        if len(sp["te"]) == 0:
            continue
        rows, w, _agw = area_block(P, sp["ag"], sp["fx"])
        out[sp["te_pos"]] = fit_predict(X[rows], y[rows], w, [X[sp["te"]]], ms, n_jobs)[0]
    return out


def global_fold_plan(pools: dict, view: str, seed: int) -> list:
    """Union folds: plan[k][area] = (split used for training, scored or not).
    An area with fewer folds cycles for training and is scored on its own
    folds only (README, Views)."""
    sp = {a: area_splits(pools[a], view, seed) for a in pools}
    K = max(len(v) for v in sp.values())
    return [{a: (sp[a][k % len(sp[a])], k < len(sp[a])) for a in pools} for k in range(K)]


def run_global(pools: dict, view: str, seed: int, n_jobs: int, cols=None, key="X35") -> dict:
    """Global arm (T1): one fit per union fold on the rows of every area."""
    out = {a: np.full(len(pools[a]["cv"]), np.nan) for a in pools}

    def mat(a, rows):
        X = pools[a][key][rows]
        return X if cols is None else X[:, cols]

    if view == "X":
        for target in pools:
            Xs, ys, ws = [], [], []
            for a in pools:
                if a == target:
                    continue
                rows, w, _agw = area_block(pools[a], pools[a]["cv"], pools[a]["fx"])
                Xs.append(mat(a, rows)), ys.append(pools[a]["y"][rows]), ws.append(w)
            te = pools[target]["cv"]
            out[target][:] = fit_predict(np.vstack(Xs), np.concatenate(ys), np.concatenate(ws),
                                         [mat(target, te)], seed, n_jobs)[0]
        return out

    plan = global_fold_plan(pools, view, seed)
    ms = seed if len(plan) == 1 else 42
    for fold in plan:
        Xs, ys, ws = [], [], []
        for a in pools:
            sp, _scored = fold[a]
            rows, w, _agw = area_block(pools[a], sp["ag"], sp["fx"])
            Xs.append(mat(a, rows)), ys.append(pools[a]["y"][rows]), ws.append(w)
        tes = [a for a in pools if fold[a][1] and len(fold[a][0]["te"])]
        preds = fit_predict(np.vstack(Xs), np.concatenate(ys), np.concatenate(ws),
                            [mat(a, fold[a][0]["te"]) for a in tes], ms, n_jobs)
        for a, p in zip(tes, preds):
            out[a][fold[a][0]["te_pos"]] = p
    return out


# ---------------------------------------------------------------------------
# Scores on disk: results/scores/<arm>__<view>.npz, one (n_seeds, n_cv_rows)
# array per area, nan where the view does not test the row.
# ---------------------------------------------------------------------------

def score_path(arm: str, view: str, scores_dir: Path = None) -> Path:
    d = SCORES if scores_dir is None else Path(scores_dir)
    return d / ("%s__%s.npz" % (arm, view))


def save_scores(arm: str, view: str, per_area: dict, seeds, meta: dict, scores_dir: Path = None):
    p = score_path(arm, view, scores_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, seeds=np.array(list(seeds)),
                        **{a: np.asarray(v, dtype=float) for a, v in per_area.items()})
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="ascii")
    return p


def load_scores(arm: str, view: str, scores_dir: Path = None) -> dict:
    with np.load(score_path(arm, view, scores_dir), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Metrics (testable rows of one area; duplicates in neither kept nor junk)
# ---------------------------------------------------------------------------

def auc_rows(y, s, m) -> float:
    from sklearn.metrics import roc_auc_score
    m = m & ~np.isnan(s)
    if not m.any() or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))


def block_table(scores, P: dict, rows, grid=GRID) -> dict:
    """threshold_oof.block generalised: per threshold, mean / worst-seed false
    auto-reject and junk caught (reviewed deletes; all deletes) on `rows`."""
    y, rev, dup = P["y_cv"], P["rev_cv"], P["dup_cv"]
    scores = np.atleast_2d(scores)
    rows = rows & ~np.isnan(scores).any(axis=0)
    kept = rows & (y == 1)
    jk = rows & (y == 0) & ~dup
    jr = jk & rev
    n_pos, n_jk, n_jr = int(kept.sum()), int(jk.sum()), int(jr.sum())
    out = {"n_pos": n_pos, "n_junk_all": n_jk, "n_junk_reviewed": n_jr,
           "n_sessions": int(len(np.unique(P["sess_cv"][rows]))) if rows.any() else 0, "T": {}}
    for T in grid:
        miss = [int(((o < T) & kept).sum()) for o in scores]
        out["T"]["%.3f" % T] = {
            "miss": miss, "miss_mean": float(np.mean(miss)), "miss_worst": int(max(miss)),
            "far_mean": 100.0 * float(np.mean(miss)) / max(n_pos, 1),
            "far_worst": 100.0 * max(miss) / max(n_pos, 1),
            "junk_reviewed": float(np.mean([100.0 * ((o < T) & jr).sum() / max(n_jr, 1) for o in scores])),
            "junk_all": float(np.mean([100.0 * ((o < T) & jk).sum() / max(n_jk, 1) for o in scores]))}
    return out


def rule_T(blocks: list, grid=GRID, mean_max=0.85, worst_max=1.0):
    """Standing rule: largest T with mean false auto-reject <= 0.85% and worst
    seed <= 1.0% in every block given.  None if no T on the grid qualifies."""
    best = None
    for T in grid:
        k = "%.3f" % T
        if all(b["n_pos"] > 0 and b["T"][k]["far_mean"] <= mean_max and b["T"][k]["far_worst"] <= worst_max
               for b in blocks):
            best = T
    return best


def matched(ref, new, P: dict, rows, t_ref: float, reviewed_only: bool = True) -> dict:
    """rt_lib.matched_operating_point on `rows` (duplicates out; junk = reviewed
    deletes when reviewed_only).  Returns per-seed lists and means."""
    rt = rtlib()
    ref, new = np.atleast_2d(ref), np.atleast_2d(new)
    m = rows & ~P["dup_cv"] & ~np.isnan(ref).any(axis=0) & ~np.isnan(new).any(axis=0)
    if reviewed_only:
        m = m & P["rev_cv"]
    y = P["y_cv"][m]
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return {}
    return rt.matched_operating_point(ref[:, m], new[:, m], y, t_ref)


def binom_upper(k: float, n: int, conf: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper bound of a proportion, in %."""
    from scipy.stats import beta
    if n <= 0:
        return float("nan")
    k = int(round(k))
    return 100.0 if k >= n else 100.0 * float(beta.ppf(conf, k + 1, n - k))


def cluster_bootstrap(stat, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.90):
    """Percentile interval of stat(row_mask_weights) under resampling of whole
    groups (sessions).  stat receives an integer weight per row (how many times
    its session was drawn) and returns a float; nan results are dropped."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    vals = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        v = stat(cnt[inv])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def weighted_auc(y, s, wts) -> float:
    """AUC with integer row weights (bootstrap multiplicities)."""
    from sklearn.metrics import roc_auc_score
    m = (wts > 0) & ~np.isnan(s)
    if not m.any() or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m], sample_weight=wts[m]))


# ---------------------------------------------------------------------------
# Freeze guard
# ---------------------------------------------------------------------------

def load_manifest(freeze_dir: Path = None) -> dict:
    fd = FREEZE if freeze_dir is None else Path(freeze_dir)
    return json.loads((fd / "manifest.json").read_text(encoding="ascii"))


def check_disk(area: str, freeze_dir: Path = None) -> dict:
    """Compare the frozen sessions with the disk: {"missing", "changed", "extra"}.
    A frozen session that is gone or whose labels.mat changed means the
    experiment's rows no longer exist as scored; later ingests are just extra."""
    rt = rtlib()
    man = load_manifest(freeze_dir)["areas"][area]
    want = {s["name"]: s["labels_sha256"] for s in man["sessions"]}
    have = {rt.rel(sd): sd for sd in rt.labeled_sessions(area)}
    missing = sorted(set(want) - set(have))
    changed = sorted(n for n in want if n in have and sha256_file(have[n] / "labels.mat") != want[n])
    return {"missing": missing, "changed": changed, "extra": sorted(set(have) - set(want))}
