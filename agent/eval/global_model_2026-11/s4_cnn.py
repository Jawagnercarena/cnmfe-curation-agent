"""
s4_cnn.py -- the CNN arms of the README (C0 per area, C1 one model for all
areas) on the frozen pool, with the September configuration unchanged.

Reused as they are (imported from ../algo_bakeoff_2026-09/train_cnn2.py):
load_corpus, GpuCorpus2, train_fold, predict, parse_variant("fixed12+nbtrace")
= 12 epochs, cosine decay, no early stopping, 2-channel trace, single member.
What is new is only who trains and who is tested: the folds, weights and views
of gm_lib (the deployed protocol), instead of train_cnn2.run's control npz.

Per fit, as in train_cnn2.run: rows without a corpus row or with weight 0 are
left out; positives are multiplied by the weighted negative / positive ratio;
model seed = 4200 + fold + seed, or seed * 100 + fold when the split is fixed.

Reads results/freeze/ and the corpus .h5 files (tag given).  Writes
results/scores/partial/<arm>__<view>__<area|ALL>__seed<seed>.npz (+ .json),
never overwriting one (resumable), and, with --assemble, the
results/scores/<arm>__<view>.npz files that s5_eval.py reads.
The queue runs SEED BY SEED so that an early stop leaves the same seeds in
every arm.  Needs a CUDA device and fails loudly without one.

Usage (ACORN python):
  python s4_cnn.py --tag gm1129 --seeds 8            run / resume the queue
  python s4_cnn.py --tag gm1129 --assemble           build the score files from complete seeds
  python s4_cnn.py --tag gm1129 --smoke --scores-dir DIR    2 epochs, seed 42, three small units
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

# The September modules resolve their own results folder at import time; point
# it at this experiment's bridge folder so nothing of theirs is touched.
os.environ.setdefault("BAKEOFF_RESULTS", str(gm.RESULTS / "bakeoff_bridge"))
sys.path.insert(0, str(gm.BAKEOFF))

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

VARIANT = "fixed12+nbtrace"
N_EXTRA = 3                 # seeds for the September-pool thresholds and view X (README)
PARTIAL = "partial"


def log(msg=""):
    print("[%s] %s" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), msg), flush=True)


def queue(n_seeds):
    q = []
    for si, seed in enumerate(gm.SEEDS[:n_seeds]):
        q += [("C0", "P", "BLA", seed), ("C0", "P", "vCA1", seed), ("C1", "P", "ALL", seed),
              ("C0", "S", "vCA1", seed), ("C0", "A", "vCA1", seed),
              ("C0", "S", "BLA", seed), ("C0", "A", "BLA", seed),
              ("C0", "S", "DG_AL", seed), ("C0", "A", "DG_AL", seed),
              ("C1", "S", "ALL", seed), ("C1", "A", "ALL", seed)]
        if si < N_EXTRA:
            q += [("C0", "Asept", "vCA1", seed), ("C1", "Asept", "ALL", seed), ("C1", "X", "ALL", seed)]
    return q


def unit_path(sdir, arm, view, area, seed) -> Path:
    return Path(sdir) / PARTIAL / ("%s__%s__%s__seed%d.npz" % (arm, view, area, seed))


# ---------------------------------------------------------------------------
# Corpus: the three areas in one GPU object
# ---------------------------------------------------------------------------

def load_all(T2, tag, root):
    Xs, trs, offs, Tn, nb, parts = [], [], [], [], [], {}
    base_r = base_t = 0
    for a in gm.AREAS:
        X, tr, off, meta, sessions, p = T2.load_corpus(a, root, tag)
        if "nb_row" not in meta:
            raise SystemExit("%s has no nb_row (build it with prep_raw_corpus2.py)" % p)
        assert int(off[-1]) == len(tr) and len(off) == len(X) + 1
        parts[a] = {"base": base_r, "n": len(X), "sessions": sessions, "sess_idx": meta["sess_idx"],
                    "cand_idx": meta["cand_idx"], "y": meta["y"], "reviewed": meta["reviewed"], "path": str(p)}
        nbr = meta["nb_row"].astype(np.int64)
        Xs.append(X), trs.append(tr), offs.append(off[:-1] + base_t), Tn.append(meta["T_new"])
        nb.append(np.where(nbr >= 0, nbr + base_r, -1))
        base_r += len(X)
        base_t += len(tr)
    off = np.concatenate(offs + [np.array([base_t], dtype=np.int64)])
    meta = {"T_new": np.concatenate(Tn), "nb_row": np.concatenate(nb)}
    return np.concatenate(Xs), np.concatenate(trs), off, meta, parts


def row_map(P, part):
    """Frozen row -> row of the combined corpus (-1: no CNN input).  Raises on
    anything that would make a fallback silent."""
    key = {(part["sessions"][int(si)], int(ci)): r
           for r, (si, ci) in enumerate(zip(part["sess_idx"], part["cand_idx"]))}
    names = P["s_name"][P["sess"]]
    crow = np.array([key.get((str(n), int(c)), -1) for n, c in zip(names, P["cand"])], dtype=np.int64)
    has = crow >= 0
    expect = np.where(P["is_bs_row"], True, P["rev"])
    if (has & ~expect).any():
        raise RuntimeError("%s: %d corpus rows belong to unreviewed candidates" % (P["area"], int((has & ~expect).sum())))
    if (part["y"][crow[has]].astype(int) != P["y"][has]).any():
        raise RuntimeError("%s: corpus labels differ from the frozen pool" % P["area"])
    if (part["reviewed"][crow[has]].astype(bool) != P["rev"][has]).any():
        raise RuntimeError("%s: corpus reviewed flags differ from the frozen pool" % P["area"])
    return np.where(has, crow + part["base"], -1), int((expect & ~has).sum()), int(expect.sum())


# ---------------------------------------------------------------------------
# One fit
# ---------------------------------------------------------------------------

def fit_and_score(T2, corpus, T_new, blocks, tests, model_seed, cfg):
    """blocks: [(P, crow, frozen rows, weights)]; tests: [(crow, frozen rows)].
    Returns ([scores per test, nan where the row has no CNN input], info)."""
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
    outs = []
    for crow, te in tests:
        cr = crow[te]
        ok = cr >= 0
        p = np.full(len(te), np.nan)
        p[ok] = T2.predict(model, corpus, cr[ok], T_new)
        outs.append(p)
    del model
    return outs, {"n_train": int(len(tr_rows)), "n_train_pos": int(tr_y.sum()), "spw": float(spw),
                  "loss_last": float(info["curve"][-1]["loss"]), "epochs": int(info["epochs_run"]),
                  "model_seed": int(model_seed)}


def to_full_1d(v, sub, full):
    pos = np.searchsorted(full["cv"], sub["cv"])
    assert (full["cv"][pos] == sub["cv"]).all()
    o = np.full(len(full["cv"]), np.nan)
    o[pos] = v
    return o


def run_unit(T2, corpus, T_new, crow, full, sept, arm, view, area, seed, cfg):
    sub = view == "Asept"
    pools = sept if sub else full
    v = "A" if sub else view
    fits = []
    out = {}
    if arm == "C0":
        P = pools[area]
        o = np.full(len(P["cv"]), np.nan)
        fixed = gm.fixed_split(P, v)
        for fi, sp in enumerate(gm.area_splits(P, v, seed)):
            if len(sp["te"]) == 0:
                continue
            rows, w, agw = gm.area_block(P, sp["ag"], sp["fx"])
            ms = seed * 100 + fi if fixed else 4200 + fi + seed
            (p,), info = fit_and_score(T2, corpus, T_new, [(P, crow[area], rows, w)],
                                       [(crow[area], sp["te"])], ms, cfg)
            o[sp["te_pos"]] = p
            info.update({"fold": fi, "agw": {area: agw}})
            fits.append(info)
        out[area] = to_full_1d(o, P, full[area]) if sub else o
    else:
        o = {a: np.full(len(pools[a]["cv"]), np.nan) for a in pools}
        if v == "X":
            for ti, target in enumerate(pools):
                blocks, agws = [], {}
                for a in pools:
                    if a == target:
                        continue
                    rows, w, agw = gm.area_block(pools[a], pools[a]["cv"], pools[a]["fx"])
                    blocks.append((pools[a], crow[a], rows, w))
                    agws[a] = agw
                (p,), info = fit_and_score(T2, corpus, T_new, blocks, [(crow[target], pools[target]["cv"])],
                                           seed * 100 + ti, cfg)
                o[target][:] = p
                info.update({"fold": ti, "target": target, "agw": agws})
                fits.append(info)
        else:
            plan = gm.global_fold_plan(pools, v, seed)
            for fi, fold in enumerate(plan):
                blocks, agws = [], {}
                for a in pools:
                    sp, _scored = fold[a]
                    rows, w, agw = gm.area_block(pools[a], sp["ag"], sp["fx"])
                    blocks.append((pools[a], crow[a], rows, w))
                    agws[a] = agw
                tes = [a for a in pools if fold[a][1] and len(fold[a][0]["te"])]
                ms = seed * 100 + fi if len(plan) == 1 else 4200 + fi + seed
                ps, info = fit_and_score(T2, corpus, T_new, blocks,
                                         [(crow[a], fold[a][0]["te"]) for a in tes], ms, cfg)
                for a, p in zip(tes, ps):
                    o[a][fold[a][0]["te_pos"]] = p
                info.update({"fold": fi, "agw": agws})
                fits.append(info)
        for a in pools:
            if not np.isnan(o[a]).all():
                out[a] = to_full_1d(o[a], pools[a], full[a]) if sub else o[a]
    return out, fits


# ---------------------------------------------------------------------------

def assemble(sdir, n_seeds):
    q = queue(n_seeds)
    groups = {}
    for arm, view, area, seed in q:
        groups.setdefault((arm, view), {}).setdefault(seed, []).append(area)
    for (arm, view), per_seed in sorted(groups.items()):
        seeds = []
        for seed in gm.SEEDS:
            if seed not in per_seed:
                break
            if not all(unit_path(sdir, arm, view, a, seed).exists() for a in per_seed[seed]):
                break
            seeds.append(seed)
        if not seeds:
            log("%s %-6s no complete seed yet" % (arm, view))
            continue
        per_area = {}
        for seed in seeds:
            for a in per_seed[seed]:
                with np.load(unit_path(sdir, arm, view, a, seed), allow_pickle=False) as z:
                    for k in z.files:
                        per_area.setdefault(k, []).append(z[k])
        per_area = {k: np.array(v) for k, v in per_area.items()}
        assert all(len(v) == len(seeds) for v in per_area.values())
        meta = {"arm": arm, "view": view, "seeds": seeds, "variant": VARIANT, "assembled_from": PARTIAL,
                "scored_rows": {k: int((~np.isnan(v).any(axis=0)).sum()) for k, v in per_area.items()},
                "written": dt.datetime.now().isoformat(timespec="seconds")}
        gm.save_scores(arm, view, per_area, seeds, meta, sdir)
        log("%s %-6s assembled %d seed(s) %s, scored rows %s" % (arm, view, len(seeds), seeds, meta["scored_rows"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)   # also read by bakeoff_tabular's early parse
    ap.add_argument("--scores-dir", default=str(gm.SCORES))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--allow-unverified", action="store_true", help="smoke tests on a trial corpus only")
    a = ap.parse_args()
    sdir = Path(a.scores_dir)
    if a.assemble:
        assemble(sdir, a.seeds)
        return
    man = gm.load_manifest()
    if not man.get("gate_all_passed"):
        raise SystemExit("REFUSED: the freeze did not pass the reproduction gate")
    ver = gm.RESULTS / "corpus" / ("verify_%s.json" % a.tag)
    if not a.allow_unverified:
        if not ver.exists():
            raise SystemExit("REFUSED: no %s (run s2_backfill.py --verify-corpus --tag %s)" % (ver, a.tag))
        vj = json.loads(ver.read_text(encoding="ascii"))
        if not all(v["ok"] for v in vj.values()):
            raise SystemExit("REFUSED: the corpus verification did not pass")
    import torch
    import train_cnn2 as T2
    if not torch.cuda.is_available():
        raise SystemExit("REFUSED: no CUDA device (the CNN arms are GPU-only by design)")
    torch.set_num_threads(max(1, a.threads))
    dev = torch.device("cuda")
    cfg = T2.parse_variant(VARIANT)
    if a.smoke:
        cfg["fixed_epochs"] = 2
    root = a.out_root or str(T2.rt.DATA_PARENT)
    t0 = time.time()
    X, tr, off, meta, parts = load_all(T2, a.tag, root)
    full = {ar: gm.load_pool(ar) for ar in gm.AREAS}
    sept = {ar: gm.load_pool(ar, keep=full[ar]["s_in_sept"]) for ar in gm.AREAS}
    crow = {}
    for ar in gm.AREAS:
        crow[ar], n_miss, n_exp = row_map(full[ar], parts[ar])
        log("%-6s corpus %s: %d rows; frozen rows with CNN input %d of %d expected (%d without: empty footprints)"
            % (ar, Path(parts[ar]["path"]).name, parts[ar]["n"], n_exp - n_miss, n_exp, n_miss))
        if not a.allow_unverified and n_miss > 0.01 * n_exp:
            raise SystemExit("REFUSED: %s misses %d expected rows" % (ar, n_miss))
    corpus = T2.GpuCorpus2(X, tr, off, meta, dev, nb=True)
    T_new = meta["T_new"].astype(np.int64)
    del X, tr
    log("corpus on %s (%s): %d rows, %.1f GB allocated; cfg %s; loaded in %.0f s"
        % (dev, torch.cuda.get_device_name(0), len(T_new), torch.cuda.memory_allocated() / 2 ** 30, cfg,
           time.time() - t0))
    if a.smoke:
        q = [("C0", "S", "DG_AL", 42), ("C0", "P", "BLA", 42), ("C1", "P", "ALL", 42)]
    else:
        q = queue(a.seeds)
    todo = [u for u in q if not unit_path(sdir, *u).exists()]
    log("queue: %d units, %d already done, %d to run" % (len(q), len(q) - len(todo), len(todo)))
    (sdir / PARTIAL).mkdir(parents=True, exist_ok=True)
    t_run = time.time()
    for i, (arm, view, area, seed) in enumerate(todo):
        t1 = time.time()
        out, fits = run_unit(T2, corpus, T_new, crow, full, sept, arm, view, area, seed, cfg)
        p = unit_path(sdir, arm, view, area, seed)
        if p.exists():
            raise SystemExit("REFUSED: %s appeared while this unit ran (two queues?)" % p)
        tmp = p.with_name(p.stem + ".partial.npz")
        np.savez_compressed(tmp, **out)
        tmp.rename(p)
        info = {"arm": arm, "view": view, "area": area, "seed": seed, "variant": VARIANT, "cfg": cfg,
                "smoke": bool(a.smoke), "corpus_tag": a.tag, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0), "seconds": round(time.time() - t1, 1), "fits": fits,
                "scored_rows": {k: int((~np.isnan(v)).sum()) for k, v in out.items()},
                "readme_sha256": man["readme_sha256"],
                "written": dt.datetime.now().isoformat(timespec="seconds")}
        p.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="ascii")
        done = time.time() - t_run
        log("%d/%d %s %-6s %-6s seed %-6d %2d fits %6.0f s (train rows %s) | elapsed %.2f h"
            % (i + 1, len(todo), arm, view, area, seed, len(fits), time.time() - t1,
               [ft["n_train"] for ft in fits][:2], done / 3600))
    log("queue finished in %.2f h" % ((time.time() - t_run) / 3600))
    if not a.smoke:
        assemble(sdir, a.seeds)


if __name__ == "__main__":
    main()
