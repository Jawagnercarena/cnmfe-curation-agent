"""
review_stats_reference.py -- reference ranges for the statistics shown in the
review window (agent/review_ui/), measured on labelled sessions.

    <PYTHON_EXE> agent/review_stats_reference.py build --area vCA1 --out FILE
                 [--limit N] [--no-movie] [--table FILE.csv]

For every labelled session of the area whose candidate files still exist (the
.pre_ingest snapshot that ingest_returns.py takes since 2026-10-12), it computes
the window's own per-candidate statistics on the review candidates -- with the
window's own code (review_ui.model.ReviewModel) -- joins them with labels.mat
and writes, per statistic, the spread among candidates labelled keep and among
candidates labelled delete.

Groups (labels.mat is the label of record; nothing is re-judged here):
  keep       label 1
  delete     label 0, not motion-tagged, not a second copy of a kept cell
  motion     motion_delete 1
  duplicate  label 0 and listed in review_duplicates.json (a second copy of a
             cell the reviewer kept; train_classifier.py's rule and cache)

Read-only on DATA_PARENT; never opens the server.  The only files written are
the JSON named by --out and the optional --table.  The whole-field statistic is
not measured (it needs one pass over every movie).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from local_config import DATA_PARENT  # noqa: E402

KEYS = ("ev_per_1000", "z_median", "z_max", "dff_peak", "dff_median", "noise_ratio",
        "wander", "occupancy", "top_share", "eta_r", "eta_shift", "area", "circularity",
        "eccentricity", "ring_contrast", "cn_correlation")
MOVIE_KEYS = ("dff_peak", "dff_median", "eta_r", "eta_shift")
GROUPS = ("keep", "delete", "motion", "duplicate")
PCTS = (5, 25, 50, 75, 95)
MIN_PER_GROUP = 5          # per-session separation needs this many of each group
SNAPSHOT = ".pre_ingest"
NEEDED = ("C_raw.txt", "C.txt", "S.txt", "spatial_footprints.mat")


def log(msg: str):
    print(msg, flush=True)


def iter_sessions(area_dir: Path):
    for task in sorted(area_dir.iterdir()):
        if not task.is_dir() or task.name.startswith("."):
            continue
        for sd in sorted(task.iterdir()):
            if sd.is_dir() and not sd.name.startswith("."):
                yield sd


def read_reviewer(sd: Path) -> str:
    f = sd / "labels_provenance.txt"
    if not f.is_file():
        return "unknown"
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lower().startswith("reviewer:"):
            return line.split(":", 1)[1].strip() or "unknown"
    return "unknown"


def read_duplicates(sd: Path, n_candidates: int):
    """(set of candidate indices, note).  Uses train_classifier.py's cache only
    when it was made for the labels.mat that is there now."""
    f = sd / "review_duplicates.json"
    if not f.is_file():
        return set(), "no review_duplicates.json"
    try:
        js = json.loads(f.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return set(), f"review_duplicates.json unreadable ({type(exc).__name__})"
    st = (sd / "labels.mat").stat()
    if js.get("labels_sig") != [int(st.st_size), int(st.st_mtime_ns)]:
        return set(), "review_duplicates.json is older than labels.mat"
    if js.get("n_candidates") != n_candidates or js.get("status") != "ok":
        return set(), "review_duplicates.json does not fit this candidate set"
    return set(int(i) for i in js.get("duplicate_candidate_indices", [])), None


def load_candidates(sd: Path):
    """SessionData of the review candidates of a labelled session, from the
    snapshot of the headless outputs.  Raises ValueError with the reason when
    the session cannot be used."""
    import scipy.io as sio
    import scipy.sparse as sp
    import features
    from review_ui.session_files import SessionData, _load_txt, review_rows

    pre = sd / SNAPSHOT
    for name in NEEDED:
        if not (pre / name).is_file():
            raise ValueError(f"{SNAPSHOT}/{name} missing")
    fp_all = np.asarray(sio.loadmat(str(pre / "spatial_footprints.mat"))["spatial_footprints"],
                        dtype=np.float32)
    if fp_all.ndim != 3:
        raise ValueError("snapshot footprints are not (N, d1, d2)")
    n_files, d1, d2 = (int(v) for v in fp_all.shape)
    with np.load(str(sd / "candidate_features.npz"), allow_pickle=False) as z:
        n_cand = (int(np.asarray(z["n_candidates"]).ravel()[0])
                  if "n_candidates" in z.files else int(len(z["feature_matrix"])))
        auto = (np.asarray(z["auto_rejected"]).ravel()
                if "auto_rejected" in z.files else np.zeros(0, np.int64))
    if n_cand != n_files:
        raise ValueError(f"snapshot holds {n_files} candidates, candidate_features.npz "
                         f"lists {n_cand}")
    rows = review_rows(n_cand, auto)
    ld = sio.loadmat(str(sd / "labels.mat"))
    labels = np.asarray(ld["labels"]).ravel().astype(int)
    motion = (np.asarray(ld["motion_delete"]).ravel().astype(int)
              if "motion_delete" in ld else np.zeros(len(labels), int))
    if len(labels) != len(rows) or len(motion) != len(labels):
        raise ValueError(f"labels.mat has {len(labels)} entries, the review set has {len(rows)}")
    C_raw_all = _load_txt(pre / "C_raw.txt")
    C_all = _load_txt(pre / "C.txt")
    S_all = _load_txt(pre / "S.txt")
    for nm, arr in (("C_raw.txt", C_raw_all), ("C.txt", C_all), ("S.txt", S_all)):
        if arr.shape[0] != n_files:
            raise ValueError(f"snapshot {nm} has {arr.shape[0]} rows, footprints have {n_files}")
    T = int(C_raw_all.shape[1])
    if C_all.shape[1] != T or S_all.shape[1] != T:
        raise ValueError("snapshot C_raw / C / S disagree on the frame count")
    Cn = features.load_cn(sd)
    if Cn is not None and Cn.shape != (d1, d2):
        Cn = None
    A_all = sp.csr_matrix(fp_all.reshape(n_files, d1 * d2))
    sess = SessionData(
        session_dir=sd, name=sd.name, layout="pending", d1=d1, d2=d2, T=T,
        footprints=np.ascontiguousarray(fp_all[rows]),
        C_raw=np.ascontiguousarray(C_raw_all[rows]), C=np.ascontiguousarray(C_all[rows]),
        S=np.ascontiguousarray(S_all[rows]),
        Cn=None if Cn is None else np.asarray(Cn, np.float32),
        cand_no=rows + 1, rows=rows, n_files=n_files, n_auto=n_files - len(rows),
        A_all=A_all, C_raw_all=C_raw_all)
    return sess, labels, motion


def session_table(sd: Path, use_movie: bool):
    """One session's per-candidate numbers: dict with 'group' (array of group
    names), one array per KEYS entry, and 'movie' (None or why not)."""
    from review_ui.model import ReviewModel
    from review_ui.movie import Movie, compute_movie_stats

    sess, labels, motion = load_candidates(sd)
    dups, dup_note = read_duplicates(sd, sess.n_files)
    model = ReviewModel(sess)
    movie_note = "not asked for" if not use_movie else None
    if use_movie:
        movie = None
        try:
            movie = Movie(sd)
            if (movie.d1, movie.d2) != (sess.d1, sess.d2) or movie.T != sess.T:
                movie_note = "movie size does not fit the traces"
            else:
                ms = compute_movie_stats(movie)
                model.attach_movie_stats(ms)
                orientation = model.orientation_check(movie)
                if orientation["ok"] is False:
                    movie_note = "orientation check failed"
                    for key in MOVIE_KEYS:
                        model.tab[key][:] = np.nan
                else:
                    for k in range(sess.K):
                        model.store_eta(model.compute_eta(k, movie, ms))
        except FileNotFoundError:
            movie_note = "no movie in the folder"
        finally:
            if movie is not None:
                movie.close()
    group = np.empty(sess.K, dtype=object)
    for k in range(sess.K):
        if labels[k] == 1:
            group[k] = "keep"
        elif motion[k] == 1:
            group[k] = "motion"
        elif int(sess.rows[k]) in dups:
            group[k] = "duplicate"
        else:
            group[k] = "delete"
    out = {"group": group, "movie": movie_note, "dup_note": dup_note, "cand": sess.rows + 1,
           "T": sess.T, "frame": (sess.d1, sess.d2)}
    for key in KEYS:
        out[key] = np.asarray(model.tab[key], np.float64).copy()
    return out


def auc(a, b) -> float:
    """Probability that a value drawn from a exceeds one drawn from b (ties half)."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = rankdata(np.concatenate([a, b]))
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def summarize(tables: dict) -> dict:
    """Per statistic: spread per group, and how well it separates keep from delete."""
    out = {}
    for key in KEYS:
        pooled = {g: [] for g in GROUPS}
        per_session = []
        for name, t in tables.items():
            v, g = t[key], t["group"]
            ok = np.isfinite(v)
            for grp in GROUPS:
                pooled[grp].append(v[ok & (g == grp)])
            a, b = v[ok & (g == "keep")], v[ok & (g == "delete")]
            if len(a) >= MIN_PER_GROUP and len(b) >= MIN_PER_GROUP:
                per_session.append(auc(a, b))
        pooled = {g: (np.concatenate(v) if v else np.zeros(0)) for g, v in pooled.items()}
        entry = {}
        for grp in GROUPS:
            v = pooled[grp]
            entry[grp] = {"n": int(len(v))}
            if len(v):
                for p, q in zip(PCTS, np.percentile(v, PCTS)):
                    entry[grp][f"p{p}"] = round(float(q), 4)
        k, d = pooled["keep"], pooled["delete"]
        if len(k) and len(d):
            lo, hi = np.percentile(k, [5, 95])
            entry["auc_keep_over_delete"] = round(auc(k, d), 4)
            entry["delete_below_keep_p5"] = round(float((d < lo).mean()), 4)
            entry["delete_above_keep_p95"] = round(float((d > hi).mean()), 4)
            m = pooled["motion"]
            if len(m):
                entry["motion_below_keep_p5"] = round(float((m < lo).mean()), 4)
                entry["motion_above_keep_p95"] = round(float((m > hi).mean()), 4)
            # of ALL reviewed candidates beyond an end of the kept range, the
            # share that was kept: what a mark is worth on this population
            every = np.concatenate([pooled[g] for g in GROUPS])
            for name, beyond_all, beyond_keep in (("below_keep_p5", every < lo, k < lo),
                                                  ("above_keep_p95", every > hi, k > hi)):
                n_beyond = int(beyond_all.sum())
                entry[f"n_{name}"] = n_beyond
                if n_beyond:
                    entry[f"kept_share_{name}"] = round(float(beyond_keep.sum() / n_beyond), 4)
        if per_session:
            entry["auc_per_session_median"] = round(float(np.median(per_session)), 4)
            entry["auc_per_session_n"] = int(len(per_session))
            entry["auc_per_session_min"] = round(float(np.min(per_session)), 4)
            entry["auc_per_session_max"] = round(float(np.max(per_session)), 4)
        out[key] = entry
    return out


def count_marks(tables: dict, stats: dict) -> dict:
    """How many LOW / HIGH marks the window would put on each candidate, per
    group, with the window's own rule (review_ui.reference) on these ranges."""
    from review_ui import reference as R
    ref = R.Reference({"schema": R.SCHEMA, "area": "", "n_sessions": 0, "groups": {},
                       "stats": stats})
    keys = [k for k in KEYS if any(ref.telling(k))]
    marks, groups = [], []
    for t in tables.values():
        m = np.zeros(len(t["group"]), np.int64)
        for key in keys:
            m += np.array([ref.flag(key, v) != "" for v in t[key]], dtype=np.int64)
        marks.append(m)
        groups.append(t["group"])
    marks, groups = np.concatenate(marks), np.concatenate(groups)
    bins = (("0", marks == 0), ("1", marks == 1), ("2", marks == 2), ("3+", marks >= 3))
    out = {"flag_ratio": R.FLAG_RATIO, "tail": R.TAIL, "statistics": keys,
           "by_group": {}, "by_marks": {}}
    for g in GROUPS:
        sel = groups == g
        out["by_group"][g] = {"n": int(sel.sum())}
        for name, b in bins:
            if sel.sum():
                out["by_group"][g][name] = round(float(b[sel].mean()), 4)
    for name, b in bins:
        out["by_marks"][name] = {"n": int(b.sum())}
        if b.sum():
            out["by_marks"][name]["kept"] = round(float((groups[b] == "keep").mean()), 4)
    return out


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="ascii")
    os.replace(str(tmp), str(path))


def cmd_build(args) -> int:
    area_dir = Path(args.data_parent) / args.area
    if not area_dir.is_dir():
        raise SystemExit(f"No area folder {area_dir}")
    out = Path(args.out).resolve()
    if DATA_PARENT.resolve() in out.parents or str(out).startswith("\\\\"):
        raise SystemExit("--out must not be under DATA_PARENT or on a network path.")
    n_all = n_labelled = 0
    todo, skipped = [], []
    for sd in iter_sessions(area_dir):
        n_all += 1
        if not (sd / "labels.mat").is_file():
            continue
        n_labelled += 1
        if not (sd / SNAPSHOT).is_dir():
            continue
        if not (sd / "candidate_features.npz").is_file():
            skipped.append([sd.name, "no candidate_features.npz"])
            continue
        todo.append(sd)
    log(f"{args.area}: {n_all} session folders, {n_labelled} labelled, "
        f"{len(todo) + len(skipped)} of those with a {SNAPSHOT} snapshot")
    if args.limit:
        todo = todo[:args.limit]
    tables, used = {}, []
    t_start = time.time()
    for i, sd in enumerate(todo):
        t0 = time.time()
        try:
            t = session_table(sd, not args.no_movie)
        except ValueError as exc:
            skipped.append([sd.name, str(exc)])
            log(f"  [{i + 1}/{len(todo)}] {sd.name}: SKIPPED -- {exc}")
            continue
        tables[sd.name] = t
        g = t["group"]
        counts = {grp: int((g == grp).sum()) for grp in GROUPS}
        used.append({"session": sd.name, "task": sd.parent.name, "reviewer": read_reviewer(sd),
                     "n_review": int(len(g)), **counts, "movie": t["movie"],
                     "duplicates": t["dup_note"], "frames": int(t["T"])})
        log(f"  [{i + 1}/{len(todo)}] {sd.name}: {len(g)} reviewed, keep {counts['keep']}, "
            f"delete {counts['delete']}, motion {counts['motion']}, duplicate "
            f"{counts['duplicate']}"
            + (f"; movie statistics not measured ({t['movie']})" if t["movie"] else "")
            + f" ({time.time() - t0:.0f} s)")
    if not tables:
        raise SystemExit("No usable session; nothing written.")
    totals = {grp: int(sum(u[grp] for u in used)) for grp in GROUPS}
    stats = summarize(tables)
    ref = {
        "schema": 1, "area": args.area, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": f"labelled sessions with a {SNAPSHOT} snapshot; statistics by "
                  f"review_ui.model.ReviewModel on the review candidates",
        "n_session_folders": n_all, "n_labelled": n_labelled,
        "n_sessions": len(used), "n_candidates": int(sum(u["n_review"] for u in used)),
        "groups": totals, "percentiles": list(PCTS),
        "n_sessions_with_movie_statistics": int(sum(1 for u in used if u["movie"] is None)),
        "not_measured": ["field_share (needs one pass over every movie)"],
        "stats": stats, "marks": count_marks(tables, stats), "sessions": used,
        "skipped": skipped,
    }
    write_json(out, ref)
    log(f"Used {len(used)} sessions, {ref['n_candidates']} reviewed candidates: {totals}; "
        f"skipped {len(skipped)}; {time.time() - t_start:.0f} s")
    log(f"Wrote {out}")
    if args.table:
        tab = Path(args.table).resolve()
        if DATA_PARENT.resolve() in tab.parents or str(tab).startswith("\\\\"):
            raise SystemExit("--table must not be under DATA_PARENT or on a network path.")
        with open(tab, "w", encoding="ascii", newline="") as f:
            f.write("session,candidate,group," + ",".join(KEYS) + "\n")
            for name, t in tables.items():
                for k in range(len(t["group"])):
                    vals = ",".join("" if not np.isfinite(t[key][k]) else f"{t[key][k]:.6g}"
                                    for key in KEYS)
                    f.write(f"{name},{int(t['cand'][k])},{t['group'][k]},{vals}\n")
        log(f"Wrote {tab}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="reference ranges for the review window statistics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="measure the statistics on labelled sessions")
    b.add_argument("--area", required=True, help="area folder under the data root")
    b.add_argument("--out", required=True, help="JSON to write")
    b.add_argument("--data-parent", default=str(DATA_PARENT))
    b.add_argument("--limit", type=int, default=0, help="first N sessions only (a trial run)")
    b.add_argument("--no-movie", action="store_true",
                   help="skip the statistics that read the movie")
    b.add_argument("--table", default=None, help="also write the per-candidate numbers (CSV)")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
