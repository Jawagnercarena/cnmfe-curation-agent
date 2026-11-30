"""
s8_confirm.py -- freeze and score for the prospective 3odor confirmation
(CONFIRM_3ODOR.md).  Nothing in this file reads a label.

What it freezes, all under results/confirm_3odor/ (or --out-dir):
  sessions.txt             the staged cohort-5 3odor sessions that had no labels
  models/xgb_vCA1.joblib   a copy of the deployed vCA1 classifier.joblib
  models/cnn_vCA1.pt       ONE CNN fit on the whole frozen vCA1 pool (September
                           config fixed12+nbtrace, the training code of s4_cnn.py)
  thresholds.json          the thresholds of the two policies, from the standing
                           rule on this experiment's out-of-fold scores
  scores/<session>__<sha8>.npz (+ .json)   per session: the frozen XGBoost score of
                           every candidate and the frozen CNN score of every
                           review-set candidate; sha8 = candidate_features.npz
  ext/                     review-set extractions (extract_confirm.m), inputs of the CNN
  manifest.json            sha256 of all of the above and of the protocol

Reads the local data root (candidate_features.npz, review_neuron.mat,
agent_run.log, Cn.mat of each session), agent/model/vCA1/classifier.joblib,
results/freeze/, results/scores/ and the corpus .h5.  Writes only under the
output folder: new files, never over an existing one (a temporary file is
renamed into place when complete).  No server path is read or written.

Sub-commands, one per call (ACORN python: torch, h5py, xgboost):
  sessions      freeze the session list
  freeze-xgb    copy the deployed joblib
  thresholds    frozen thresholds
  fit-cnn       the CNN fit [--parity: first repeat one unit of the queue; --smoke: 2 epochs]
  check         CNN inputs built here equal the corpus rows, on labelled pool sessions
  score         every listed session that is curated and not scored yet [--limit N]
  status        one line per session
  seal          manifest.json
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

os.environ.setdefault("BAKEOFF_RESULTS", str(gm.RESULTS / "bakeoff_bridge"))
sys.path.insert(0, str(gm.BAKEOFF))

AREA, TASK = "vCA1", "3odor"
TAG = "gm1129"
VARIANT = "fixed12+nbtrace"
SEED = 42
MODEL_SEED = SEED * 100             # s4_cnn.py's rule for a fixed split: seed * 100 + fold
N_EXPECTED = 64
RULE_MEAN, RULE_WORST = 0.85, 1.0
PROTOCOL = HERE / "CONFIRM_3ODOR.md"
MAX_MATLAB_RUNS = 2
CHECK_SESSIONS = 4


def log(msg=""):
    print("[%s] %s" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), msg), flush=True)


def fwd(p) -> str:
    return str(p).replace("\\", "/")


def write_once(path: Path, data: bytes):
    if path.exists():
        raise SystemExit("REFUSED: %s exists (nothing is overwritten)" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    tmp.rename(path)


def write_json(path: Path, obj):
    write_once(path, (json.dumps(obj, indent=1, default=float) + "\n").encode("ascii"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="ascii"))


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def task_root(rt) -> Path:
    return rt.DATA_ROOT[AREA] / TASK


def discover(rt):
    """Cohort-5 3odor sessions without labels: tifs still waiting in the task
    folder and session folders with no labels.mat."""
    names = {}
    for p in sorted(task_root(rt).iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_file() and p.suffix.lower() == ".tif":
            nm, kind = p.stem, "tif"
        elif p.is_dir():
            nm, kind = p.name, "folder"
        else:
            continue
        if rt.animal_of(AREA, nm) not in gm.COHORT5:
            continue
        if kind == "folder" and (p / "labels.mat").exists():
            continue
        names[nm] = kind
    return names


def read_sessions(conf: Path):
    p = conf / "sessions.txt"
    if not p.exists():
        raise SystemExit("no %s (run the 'sessions' sub-command first)" % p)
    return [ln.strip() for ln in p.read_text(encoding="ascii").splitlines() if ln.strip()]


def do_sessions(conf: Path, expect: int):
    rt = gm.rtlib()
    names = discover(rt)
    P = gm.load_pool(AREA)
    pool = {str(n).split("/")[-1] for n in P["s_name"]}
    both = sorted(set(names) & pool)
    if both:
        raise SystemExit("REFUSED: %d listed sessions are in the frozen pool: %s" % (len(both), both[:3]))
    by_an = {}
    for n in names:
        by_an[rt.animal_of(AREA, n)] = by_an.get(rt.animal_of(AREA, n), 0) + 1
    log("%d unlabelled cohort-5 %s sessions (%d still a tif, %d a folder); per animal %s"
        % (len(names), TASK, sum(1 for k in names.values() if k == "tif"),
           sum(1 for k in names.values() if k == "folder"), dict(sorted(by_an.items()))))
    if expect and len(names) != expect:
        raise SystemExit("REFUSED: expected %d sessions, found %d" % (expect, len(names)))
    p = conf / "sessions.txt"
    txt = "".join(n + "\n" for n in sorted(names))
    if p.exists():
        same = p.read_text(encoding="ascii") == txt
        log("%s exists and is %s the sessions on disk now" % (p, "identical to" if same else "DIFFERENT from"))
        return
    write_once(p, txt.encode("ascii"))
    log("wrote %s" % p)


# ---------------------------------------------------------------------------
# Frozen XGBoost
# ---------------------------------------------------------------------------

def xgb_paths(conf: Path):
    return conf / "models" / "xgb_vCA1.joblib", conf / "models" / "xgb_vCA1.json"


def do_freeze_xgb(conf: Path):
    import joblib
    src = gm.AGENT / "model" / AREA / "classifier.joblib"
    dst, info_p = xgb_paths(conf)
    sha = gm.sha256_file(src)
    if dst.exists():
        same = gm.sha256_file(dst) == sha
        log("%s exists; the deployed joblib is %s it" % (dst, "identical to" if same else "DIFFERENT from"))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copy2(str(src), str(tmp))
    if gm.sha256_file(tmp) != sha:
        raise SystemExit("REFUSED: the copy does not read back identical")
    tmp.rename(dst)
    m = joblib.load(dst)
    info = {"source": fwd(src), "sha256": sha, "bytes": src.stat().st_size,
            "source_mtime": dt.datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds"),
            "copied": dt.datetime.now().isoformat(timespec="seconds")}
    for k in ("model_type", "reject_threshold", "n_features", "feature_version", "n_sessions", "agent_weight"):
        info[k] = m.get(k)
    write_json(info_p, info)
    log("frozen XGBoost: %s (sha256 %s, %s sessions, threshold %s, %s features)"
        % (dst.name, sha[:12], info["n_sessions"], info["reject_threshold"], info["n_features"]))


def load_xgb(conf: Path):
    import joblib
    dst, info_p = xgb_paths(conf)
    info = read_json(info_p)
    if gm.sha256_file(dst) != info["sha256"]:
        raise SystemExit("REFUSED: %s no longer has the recorded hash" % dst)
    return joblib.load(dst), info


def xgb_score(m, X):
    """curator.py's scoring: scaler, then the positive-class probability."""
    return m["clf"].predict_proba(m["scaler"].transform(X))[:, 1]


# ---------------------------------------------------------------------------
# Frozen thresholds (standing rule on this experiment's out-of-fold scores)
# ---------------------------------------------------------------------------

def do_thresholds(conf: Path):
    import s5_eval as ev
    _, xinfo = load_xgb(conf)
    base_t = float(xinfo["reject_threshold"])
    P = gm.load_pool(AREA)
    S = ev.Scores(gm.SCORES)
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"), "base_threshold": base_t,
           "rule": {"mean_max": RULE_MEAN, "worst_max": RULE_WORST, "grid": list(gm.GRID)},
           "blocks": ["fully_reviewed", "all"], "views": {}}
    full = ~P["censored_cv"]
    everything = np.ones(len(P["cv"]), dtype=bool)
    for view in ("S", "A"):
        t0, b0 = S.get("T0", view, AREA), S.get("B0", view, AREA)
        n = min(len(t0), len(b0))
        t0, b0 = t0[:n], b0[:n]
        # two-stage policy: rejected when XGBoost < base threshold OR blend < t
        two = np.where(t0 < base_t, 0.0, b0)
        v = {"n_seeds": int(n)}
        for name, sc in (("X", t0), ("B", two)):
            bts = [gm.block_table(sc, P, full), gm.block_table(sc, P, everything)]
            T = gm.rule_T(bts, mean_max=RULE_MEAN, worst_max=RULE_WORST)
            v[name] = {"threshold": T, "table": {
                blk: {k: {"far_mean": bt["T"][k]["far_mean"], "far_worst": bt["T"][k]["far_worst"],
                          "junk": bt["T"][k]["junk_reviewed"]} for k in bt["T"]}
                for blk, bt in zip(out["blocks"], bts)}}
        bt0 = gm.block_table(t0, P, full)
        k0 = "%.3f" % base_t
        v["base_far_fully_reviewed"] = bt0["T"][k0]["far_mean"]
        v["base_junk_fully_reviewed"] = bt0["T"][k0]["junk_reviewed"]
        out["views"][view] = v
        log("view %s (%d seeds): base XGBoost at %.2f misses %.2f%% and catches %.1f%% of junk (fully reviewed)"
            % (view, n, base_t, v["base_far_fully_reviewed"], v["base_junk_fully_reviewed"]))
        for name, label in (("X", "raise the XGBoost threshold"), ("B", "XGBoost %.2f + blend" % base_t)):
            T = v[name]["threshold"]
            if T is None:
                log("   %s: no threshold on the grid satisfies the rule" % label)
                continue
            k = "%.3f" % T
            f_, a_ = v[name]["table"]["fully_reviewed"][k], v[name]["table"]["all"][k]
            log("   %-30s rule threshold %.3f | fully reviewed %.2f%% (worst %.2f%%) / junk %.1f%% | all %.2f%% "
                "(worst %.2f%%) / junk %.1f%%" % (label, T, f_["far_mean"], f_["far_worst"], f_["junk"],
                                                 a_["far_mean"], a_["far_worst"], a_["junk"]))
    s = out["views"]["S"]
    out["frozen"] = {"view": "S", "t_X": s["X"]["threshold"], "t_B": s["B"]["threshold"],
                     "base_far": s["base_far_fully_reviewed"],
                     "extra_budget": RULE_MEAN - s["base_far_fully_reviewed"]}
    log("FROZEN (view S): t_X %s, t_B %s, extra-miss budget %.2f%% - %.2f%% = %.2f%%"
        % (out["frozen"]["t_X"], out["frozen"]["t_B"], RULE_MEAN, out["frozen"]["base_far"],
           out["frozen"]["extra_budget"]))
    write_json(conf / "thresholds.json", out)
    log("wrote %s" % (conf / "thresholds.json"))


# ---------------------------------------------------------------------------
# Frozen CNN
# ---------------------------------------------------------------------------

def cnn_paths(conf: Path):
    return conf / "models" / "cnn_vCA1.pt", conf / "models" / "cnn_vCA1.json"


def cuda():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("REFUSED: no CUDA device")
    return torch.device("cuda")


def train_model(T2, corpus, T_new, blocks, model_seed, cfg):
    """The training half of s4_cnn.fit_and_score, line for line, returning the model."""
    rt = T2.rt
    tr_rows, tr_y, tr_w = [], [], []
    for P, crow, rows, w in blocks:
        cr = crow[rows]
        keep = (cr >= 0) & (w > 0)
        tr_rows.append(cr[keep]), tr_y.append(P["y"][rows][keep]), tr_w.append(w[keep])
    tr_rows, tr_y, tr_w = np.concatenate(tr_rows), np.concatenate(tr_y).astype(int), np.concatenate(tr_w)
    spw = rt.spw_of(tr_y, tr_w)
    tr_w = tr_w * np.where(tr_y == 1, spw, 1.0)
    none = np.zeros(0, dtype=int)
    model, info = T2.train_fold(corpus, T_new, tr_rows, tr_y, tr_w, none, none, int(model_seed), cfg)
    return model, {"n_train": int(len(tr_rows)), "n_train_pos": int(tr_y.sum()), "spw": float(spw),
                   "loss_curve": [float(h["loss"]) for h in info["curve"]], "epochs": int(info["epochs_run"]),
                   "model_seed": int(model_seed)}


def load_area_corpus(T2, root):
    import s4_cnn as s4
    X, tr, off, meta, sessions, p = T2.load_corpus(AREA, root, TAG)
    if "nb_row" not in meta:
        raise SystemExit("%s has no nb_row" % p)
    part = {"base": 0, "n": len(X), "sessions": sessions, "sess_idx": meta["sess_idx"],
            "cand_idx": meta["cand_idx"], "y": meta["y"], "reviewed": meta["reviewed"], "path": str(p)}
    P = gm.load_pool(AREA)
    crow, n_miss, n_exp = s4.row_map(P, part)
    log("corpus %s: %d rows; frozen rows with CNN input %d of %d expected" % (p.name, len(X), n_exp - n_miss, n_exp))
    return X, tr, off, meta, P, crow, p


def do_fit_cnn(conf: Path, parity: bool, smoke: bool, threads: int):
    import torch
    import train_cnn2 as T2
    from sklearn.metrics import roc_auc_score
    dst, info_p = cnn_paths(conf)
    if dst.exists():
        raise SystemExit("REFUSED: %s exists (nothing is overwritten)" % dst)
    dev = cuda()
    torch.set_num_threads(max(1, threads))
    cfg = T2.parse_variant(VARIANT)
    if smoke:
        cfg["fixed_epochs"] = 2
    root = str(T2.rt.DATA_PARENT)
    X, tr, off, meta, P, crow, cpath = load_area_corpus(T2, root)
    corpus = T2.GpuCorpus2(X, tr, off, {"T_new": meta["T_new"], "nb_row": meta["nb_row"]}, dev, nb=True)
    T_new = meta["T_new"].astype(np.int64)
    del X, tr
    info = {"variant": VARIANT, "cfg": cfg, "smoke": bool(smoke), "corpus": fwd(cpath),
            "corpus_bytes": cpath.stat().st_size, "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "area": AREA}

    if parity:
        # one unit of the queue again (C0, view P, vCA1, seed 42) through train_model
        sp = list(gm.area_splits(P, "P", SEED))[0]
        rows, w, _agw = gm.area_block(P, sp["ag"], sp["fx"])
        model, pinfo = train_model(T2, corpus, T_new, [(P, crow, rows, w)], SEED * 100 + 0, cfg)
        cr = crow[sp["te"]]
        ok = cr >= 0
        mine = np.full(len(sp["te"]), np.nan)
        mine[ok] = T2.predict(model, corpus, cr[ok], T_new)
        with np.load(gm.SCORES / "partial" / ("C0__P__%s__seed%d.npz" % (AREA, SEED))) as z:
            ref = z[AREA][sp["te_pos"]]
        both = ~np.isnan(mine) & ~np.isnan(ref)
        y = P["y"][sp["te"]][both]
        rev = (P["rev"] & ~P["dup"])[sp["te"]][both]
        d = np.abs(mine[both] - ref[both])
        info["parity"] = {"unit": "C0 P %s seed %d" % (AREA, SEED), "n_rows": int(both.sum()),
                          "n_train": pinfo["n_train"], "max_abs_diff": float(d.max()),
                          "median_abs_diff": float(np.median(d)),
                          "corr": float(np.corrcoef(mine[both], ref[both])[0, 1]),
                          "auc_reviewed_mine": float(roc_auc_score(y[rev], mine[both][rev])),
                          "auc_reviewed_queue": float(roc_auc_score(y[rev], ref[both][rev]))}
        log("parity with the queue's unit: %s" % info["parity"])
        del model

    rows, w, agw = gm.area_block(P, P["cv"], P["fx"])
    model, finfo = train_model(T2, corpus, T_new, [(P, crow, rows, w)], MODEL_SEED, cfg)
    info.update(finfo)
    info["agent_weight"] = float(agw)
    info["n_pool_sessions"] = int(len(P["s_name"]))
    # in-sample look (not evidence of anything: the model saw these rows)
    cv = P["cv"]
    cr = crow[cv]
    ok = cr >= 0
    ins = np.full(len(cv), np.nan)
    ins[ok] = T2.predict(model, corpus, cr[ok], T_new)
    m = ok & P["rev_cv"] & ~P["dup_cv"]
    with np.load(gm.SCORES / "C0__S.npz") as z:
        oof = z[AREA][0]
    mm = m & ~np.isnan(oof)
    info["in_sample"] = {"n_rows": int(m.sum()), "auc_reviewed": float(roc_auc_score(P["y_cv"][m], ins[m])),
                         "corr_with_out_of_fold_seed42": float(np.corrcoef(ins[mm], oof[mm])[0, 1]),
                         "auc_reviewed_out_of_fold_seed42": float(roc_auc_score(P["y_cv"][mm], oof[mm]))}
    log("fit: %d training rows (%d kept), loss %.4f -> %.4f; in-sample %s"
        % (info["n_train"], info["n_train_pos"], info["loss_curve"][0], info["loss_curve"][-1], info["in_sample"]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(tmp))
    tmp.rename(dst)
    # read back into a new network and compare on a slice
    m2 = T2.Net2(2).to(dev)
    m2.load_state_dict(torch.load(str(dst), map_location=dev))
    sl = cr[ok][:2000]
    a, b = T2.predict(model, corpus, sl, T_new), T2.predict(m2, corpus, sl, T_new)
    info["reload_max_abs_diff"] = float(np.abs(a - b).max())
    info["sha256"] = gm.sha256_file(dst)
    info["written"] = dt.datetime.now().isoformat(timespec="seconds")
    write_json(info_p, info)
    log("frozen CNN: %s (sha256 %s); read back, max difference on 2000 rows %.2e"
        % (dst.name, info["sha256"][:12], info["reload_max_abs_diff"]))


def load_cnn(conf: Path, T2, dev):
    import torch
    dst, info_p = cnn_paths(conf)
    info = read_json(info_p)
    if gm.sha256_file(dst) != info["sha256"]:
        raise SystemExit("REFUSED: %s no longer has the recorded hash" % dst)
    model = T2.Net2(2).to(dev)
    model.load_state_dict(torch.load(str(dst), map_location=dev))
    model.eval()
    return model, info


# ---------------------------------------------------------------------------
# CNN inputs of one session (the corpus builder's code path, for explicit files)
# ---------------------------------------------------------------------------

def session_inputs(P1, P2, ext_path: Path, sd: Path, rel: str, animal, n_review: int, animal_params: dict):
    """prep_raw_corpus.session_raw (agent branch) + prep_raw_corpus2.build for one
    session, reading the extraction from an explicit file.  Returns a dict, or a
    reason string."""
    import scipy.io as sio
    m = sio.loadmat(str(ext_path))
    d1, d2 = int(np.asarray(m["d1"]).flat[0]), int(np.asarray(m["d2"]).flat[0])
    A = m["A"]
    A = np.asarray(A.toarray() if hasattr(A, "toarray") else A, dtype=float)
    C_raw = np.asarray(m["C_raw"], dtype=float)
    if A.shape[1] != n_review or A.shape[0] != d1 * d2 or C_raw.shape[0] != n_review:
        return "extraction A %s, C_raw %s vs review set %d / d1*d2 %d" % (A.shape, C_raw.shape, n_review, d1 * d2)
    colmax = A.max(axis=0)
    colmax[colmax <= 0] = 1.0
    An = A / colmax
    if An.shape[1] >= 2:
        part = np.partition(An, -2, axis=1)
        max1, max2 = part[:, -1].copy(), part[:, -2].copy()
        del part
    else:
        max1, max2 = An.max(axis=1), np.zeros(An.shape[0])
    arg1 = An.argmax(axis=1)
    del An
    Cn_raw = np.asarray(m["Cn"], dtype=float) if "Cn" in m else P1.rt.load_cn(sd / "Cn.mat")
    P1.PATCH = 32
    P1._GRID.clear()
    gsig, gsrc = P1.gsig_of({"session_dir": sd, "animal": animal}, animal_params)
    avg = P1.avg_factor(rel)
    Cn, cn_status = P1.prep_cn(Cn_raw, d1, d2)
    images, traces, kept_j, cents = [], [], [], []
    for j in range(n_review):
        fp = A[:, j].reshape((d1, d2), order="F")
        oth = np.where(arg1 == j, max2, max1).reshape((d1, d2), order="F")
        made = P1.make_patch(fp, Cn, oth, gsig)
        if made is None:
            continue
        patch, g = made
        images.append(patch)
        traces.append(P1.prep_trace(C_raw[j], avg))
        kept_j.append(j)
        cents.append((g["cy"], g["cx"]))
    if not kept_j:
        return "no candidate with a footprint"
    nb = P2.neighbours(C_raw[np.asarray(kept_j)], np.asarray(cents, dtype=float))[0]
    T_new = np.array([len(t) for t in traces], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(T_new)]).astype(np.int64)
    return {"X": np.stack(images), "tr": np.concatenate(traces), "off": off, "T_new": T_new,
            "nb_row": np.asarray(nb, dtype=np.int64), "kept_j": np.asarray(kept_j, dtype=np.int64),
            "gsig": float(gsig), "gsig_source": gsrc, "avg": int(avg), "T": int(C_raw.shape[1]),
            "cn": cn_status, "d1": d1, "d2": d2}


def cnn_predict(T2, model, dev, inp):
    corpus = T2.GpuCorpus2(inp["X"], inp["tr"], inp["off"], {"T_new": inp["T_new"], "nb_row": inp["nb_row"]},
                           dev, nb=True)
    return T2.predict(model, corpus, np.arange(len(inp["X"])), inp["T_new"])


def do_check(conf: Path):
    """Inputs built by session_inputs equal the corpus rows, on labelled pool sessions."""
    import h5py
    import prep_raw_corpus as P1
    import prep_raw_corpus2 as P2
    import train_cnn2 as T2
    rt = gm.rtlib()
    dev = cuda()
    model, _ = load_cnn(conf, T2, dev)
    P = gm.load_pool(AREA)
    animal_params = json.loads((rt.AGENT / "config" / "animal_params.json").read_text())
    cpath = Path(T2.rt.DATA_PARENT) / AREA / ".feature_expansion" / "_raw_corpus" / ("%s_raw_corpus_%s.h5" % (AREA, TAG))
    agent = [int(i) for i in np.where(~P["s_is_bs"])[0]
             if (rt.EXT[AREA] / (rt.key(str(P["s_name"][i])) + ".mat")).exists()]
    # one fully reviewed and one censored session of this task, then one of each from other tasks
    pick = []
    for same_task in (True, False):
        for want_cens in (False, True):
            for i in agent:
                if (str(P["s_name"][i]).startswith(TASK + "/")) == same_task and bool(P["s_censored"][i]) == want_cens:
                    pick.append(i)
                    break
    all_ok = len(pick) > 0
    with h5py.File(cpath, "r") as h:
        sessions = [s.decode() if isinstance(s, bytes) else str(s) for s in h["sessions"][:]]
        sess_idx = h["sess_idx"][:]
        for i in pick[:CHECK_SESSIONS]:
            rel = str(P["s_name"][i])
            rows = np.where(sess_idx == sessions.index(rel))[0]
            rs, re_ = int(rows[0]), int(rows[-1]) + 1
            assert (rows == np.arange(rs, re_)).all()
            pr = P["sess"] == i
            n_review = int(P["rev"][pr].sum())
            inp = session_inputs(P1, P2, rt.EXT[AREA] / (rt.key(rel) + ".mat"), rt.DATA_ROOT[AREA] / rel, rel,
                                 rt.animal_of(AREA, rel), n_review, animal_params)
            if isinstance(inp, str):
                log("CHECK %s: %s" % (rel, inp))
                all_ok = False
                continue
            review_idx = np.sort(P["cand"][pr][P["rev"][pr]])
            off = h["trace_offsets"][rs:re_ + 1].astype(np.int64)
            nb_h = h["nb_row"][rs:re_].astype(np.int64)
            same = {"candidates": np.array_equal(review_idx[inp["kept_j"]], h["cand_idx"][rs:re_]),
                    "images": np.array_equal(inp["X"], h["images"][rs:re_]),
                    "traces": np.array_equal(inp["tr"], h["trace_data"][int(off[0]):int(off[-1])]),
                    "trace lengths": np.array_equal(inp["T_new"], h["T_new"][rs:re_]),
                    "neighbours": np.array_equal(inp["nb_row"], np.where(nb_h >= 0, nb_h - rs, -1))}
            ref = {"X": h["images"][rs:re_], "tr": h["trace_data"][int(off[0]):int(off[-1])], "off": off - off[0],
                   "T_new": h["T_new"][rs:re_].astype(np.int64), "nb_row": np.where(nb_h >= 0, nb_h - rs, -1)}
            d = float(np.abs(cnn_predict(T2, model, dev, inp) - cnn_predict(T2, model, dev, ref)).max())
            good = all(same.values()) and d < 1e-6
            all_ok = all_ok and good
            log("CHECK %-58s %3d rows (%s) %s | max score difference %.1e -> %s"
                % (rel, len(rows), "censored" if P["s_censored"][i] else "fully reviewed",
                   ", ".join("%s %s" % (k, "same" if v else "DIFFERENT") for k, v in same.items()), d,
                   "ok" if good else "FAIL"))
    log("INPUT PARITY %s" % ("PASSED" if all_ok else "FAILED"))
    sys.exit(0 if all_ok else 1)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def matlab_runs():
    import s2_backfill as bf
    return bf.matlab_runs()


def run_extraction(conf: Path, pairs: list):
    """pairs: [(session dir, output .mat)].  One MATLAB call; refused when two runs are active."""
    _p = str(gm.AGENT)
    if _p not in sys.path:
        sys.path.insert(0, _p)
    from local_config import MATLAB_EXE
    n = matlab_runs()
    log("MATLAB runs active now: %d (limit %d including this one)" % (n, MAX_MATLAB_RUNS))
    if n >= MAX_MATLAB_RUNS:
        log("NOT extracting: %d MATLAB runs are already active; run 'score' again later" % n)
        return False
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    lf = conf / "logs" / ("extract_%s.txt" % stamp)
    write_once(lf, "".join("%s|%s\n" % (fwd(sd), fwd(out)) for sd, out in pairs).encode("ascii"))
    script = "cd('%s'); extract_confirm('%s', '%s')" % (fwd(HERE), fwd(gm.AGENT.parent), fwd(lf))
    assert "%" not in script
    logfile = conf / "logs" / ("extract_%s.log" % stamp)
    log("MATLAB -batch: %s" % script)
    with open(logfile, "w", encoding="ascii", errors="replace") as fh:
        r = subprocess.run([str(MATLAB_EXE), "-batch", script], stdout=fh, stderr=subprocess.STDOUT)
    log("MATLAB exit code %d (a zero does not mean every session worked); log %s" % (r.returncode, logfile))
    for ln in logfile.read_text(encoding="ascii", errors="replace").splitlines():
        if "done:" in ln or "FAILED" in ln:
            log("   " + ln.strip())
    return True


def session_state(rt, conf: Path, name: str):
    sd = task_root(rt) / name
    st = {"name": name, "dir": sd, "curated": False, "scored": None, "sha": None,
          "labels": (sd / "labels.mat").exists(), "pushed": (sd / "review_assigned.txt").exists()}
    cf = sd / "candidate_features.npz"
    if sd.is_dir() and cf.exists() and (sd / "review_neuron.mat").exists():
        st["curated"] = True
        st["sha"] = gm.sha256_file(cf)
        p = conf / "scores" / ("%s__%s.npz" % (name, st["sha"][:8]))
        st["scored"] = p if p.exists() else None
        st["score_path"] = p
        st["ext_path"] = conf / "ext" / ("%s__%s__%s.mat" % (TASK, name, st["sha"][:8]))
    return st


def do_score(conf: Path, limit: int, threads: int):
    import torch
    import prep_raw_corpus as P1
    import prep_raw_corpus2 as P2
    import train_cnn2 as T2
    rt = gm.rtlib()
    names = read_sessions(conf)
    xgb, xinfo = load_xgb(conf)
    states = [session_state(rt, conf, n) for n in names]
    todo = [s for s in states if s["curated"] and s["scored"] is None]
    log("%d listed, %d curated, %d scored already, %d to score%s"
        % (len(states), sum(s["curated"] for s in states), sum(s["scored"] is not None for s in states), len(todo),
           (" (limited to %d)" % limit) if limit else ""))
    if limit:
        todo = todo[:limit]
    if not todo:
        return
    need = [(s["dir"], s["ext_path"]) for s in todo if not s["ext_path"].exists()]
    if need:
        (conf / "ext").mkdir(parents=True, exist_ok=True)
        run_extraction(conf, need)
    dev = cuda()
    torch.set_num_threads(max(1, threads))
    model, cinfo = load_cnn(conf, T2, dev)
    animal_params = json.loads((rt.AGENT / "config" / "animal_params.json").read_text())
    n_done = 0
    for s in todo:
        name, sd = s["name"], s["dir"]
        rel = "%s/%s" % (TASK, name)
        if not s["ext_path"].exists():
            log("SKIP %s: no extraction yet" % name)
            continue
        if gm.sha256_file(sd / "candidate_features.npz") != s["sha"]:
            log("SKIP %s: candidate_features.npz changed while this ran" % name)
            continue
        with np.load(sd / "candidate_features.npz", allow_pickle=False) as z:
            X = np.asarray(z["feature_matrix"], dtype=float)
            ar = np.sort(np.asarray(z["auto_rejected"], dtype=np.int64))
            n_cand = int(np.asarray(z["n_candidates"]).flat[0])
        if len(X) != n_cand or X.shape[1] != int(xinfo["n_features"]):
            log("SKIP %s: feature matrix %s vs n_candidates %d / model features %s"
                % (name, X.shape, n_cand, xinfo["n_features"]))
            continue
        px = xgb_score(xgb, X)
        review_idx = np.setdiff1d(np.arange(n_cand), ar)
        inp = session_inputs(P1, P2, s["ext_path"], sd, rel, rt.animal_of(AREA, name), len(review_idx),
                             animal_params)
        if isinstance(inp, str):
            log("SKIP %s: %s" % (name, inp))
            continue
        pc = np.full(n_cand, np.nan)
        pc[review_idx[inp["kept_j"]]] = cnn_predict(T2, model, dev, inp)
        mine = np.where(px < float(xinfo["reject_threshold"]))[0]
        meta = {"session": name, "task": TASK, "area": AREA, "n_candidates": n_cand, "n_auto_rejected": int(len(ar)),
                "n_review": int(len(review_idx)), "n_cnn": int((~np.isnan(pc)).sum()),
                "candidate_features_sha256": s["sha"],
                "review_neuron_sha256": gm.sha256_file(sd / "review_neuron.mat"),
                "extraction_sha256": gm.sha256_file(s["ext_path"]),
                "xgb_sha256": xinfo["sha256"], "cnn_sha256": cinfo["sha256"],
                "curation_equals_frozen_xgb": bool(np.array_equal(mine, ar)),
                "labels_present_at_scoring": bool((sd / "labels.mat").exists()),
                "pushed_at_scoring": bool((sd / "review_assigned.txt").exists()),
                "gsig": inp["gsig"], "gsig_source": inp["gsig_source"], "avg": inp["avg"], "T": inp["T"],
                "cn": inp["cn"], "scored": dt.datetime.now().isoformat(timespec="seconds")}
        p = s["score_path"]
        if p.exists():
            raise SystemExit("REFUSED: %s appeared while this ran" % p)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(tmp, xgb=px, cnn=pc, auto_rejected=ar, review_idx=review_idx,
                            n_candidates=np.array([n_cand]))
        tmp.rename(p)
        meta["scores_sha256"] = gm.sha256_file(p)
        write_json(p.with_suffix(".json"), meta)
        n_done += 1
        log("SCORED %-50s N %3d, review set %3d, CNN %3d | curation = frozen XGBoost: %s | labels present: %s"
            % (name, n_cand, len(review_idx), meta["n_cnn"], meta["curation_equals_frozen_xgb"],
               meta["labels_present_at_scoring"]))
    log("scored %d of %d" % (n_done, len(todo)))


def do_status(conf: Path):
    rt = gm.rtlib()
    names = read_sessions(conf)
    c = {"tif": 0, "running": 0, "curated": 0, "scored": 0, "scored_before_labels": 0, "pushed": 0, "labels": 0}
    for n in names:
        s = session_state(rt, conf, n)
        if s["scored"] is not None:
            j = read_json(s["scored"].with_suffix(".json"))
            state = "SCORED"
            c["scored"] += 1
            c["scored_before_labels"] += int(not j["labels_present_at_scoring"])
        elif s["curated"]:
            state = "CURATED, not scored"
        elif s["dir"].is_dir():
            state = "RUNNING or held"
            c["running"] += 1
        else:
            state = "waiting (tif)"
            c["tif"] += 1
        c["curated"] += int(s["curated"])
        c["pushed"] += int(s["pushed"])
        c["labels"] += int(s["labels"])
        print("%-52s %-20s%s%s" % (n, state, "  pushed" if s["pushed"] else "", "  LABELS" if s["labels"] else ""))
    print("listed %d | waiting %d | running or held %d | curated %d | scored %d (%d before any labels) | pushed %d | "
          "labelled %d" % (len(names), c["tif"], c["running"], c["curated"], c["scored"], c["scored_before_labels"],
                           c["pushed"], c["labels"]))


def do_seal(conf: Path):
    if not PROTOCOL.exists():
        raise SystemExit("no %s" % PROTOCOL)
    xj, cj = read_json(xgb_paths(conf)[1]), read_json(cnn_paths(conf)[1])
    th = read_json(conf / "thresholds.json")
    man = {"sealed": dt.datetime.now().isoformat(timespec="seconds"),
           "protocol_sha256": gm.sha256_file(PROTOCOL),
           "sessions_sha256": gm.sha256_file(conf / "sessions.txt"), "n_sessions": len(read_sessions(conf)),
           "xgb_sha256": xj["sha256"], "xgb_n_sessions": xj["n_sessions"], "xgb_threshold": xj["reject_threshold"],
           "cnn_sha256": cj["sha256"], "cnn_variant": cj["variant"], "cnn_smoke": cj["smoke"],
           "thresholds_sha256": gm.sha256_file(conf / "thresholds.json"), "frozen": th["frozen"],
           "s8_confirm_sha256": gm.sha256_file(HERE / "s8_confirm.py"),
           "extract_confirm_sha256": gm.sha256_file(HERE / "extract_confirm.m"),
           "experiment_readme_sha256": gm.sha256_file(HERE / "README.md")}
    write_json(conf / "manifest.json", man)
    log("sealed: %s" % json.dumps(man["frozen"]))
    log("wrote %s" % (conf / "manifest.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sessions", "freeze-xgb", "thresholds", "fit-cnn", "check", "score", "status",
                                    "seal"])
    ap.add_argument("--out-dir", default=str(gm.RESULTS / "confirm_3odor"))
    ap.add_argument("--expect", type=int, default=N_EXPECTED, help="sessions: refuse another count (0 = any)")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)    # also read by bakeoff_tabular's early parse
    a = ap.parse_args()
    conf = Path(a.out_dir)
    conf.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sessions":
        do_sessions(conf, a.expect)
    elif a.cmd == "freeze-xgb":
        do_freeze_xgb(conf)
    elif a.cmd == "thresholds":
        do_thresholds(conf)
    elif a.cmd == "fit-cnn":
        do_fit_cnn(conf, a.parity, a.smoke, a.threads)
    elif a.cmd == "check":
        do_check(conf)
    elif a.cmd == "score":
        do_score(conf, a.limit, a.threads)
    elif a.cmd == "status":
        do_status(conf)
    elif a.cmd == "seal":
        do_seal(conf)


if __name__ == "__main__":
    main()
