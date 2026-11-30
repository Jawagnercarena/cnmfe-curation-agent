"""
noise_flag.py -- ADVISORY dim-session flag from a movie's relative noise.

Advisory only: nothing here changes a CNMFe parameter.  The seed (min_corr) is
still set by hand in config/param_overrides.json.  The flag exists so that its
calls can be compared with the hand calls over the next sessions; once they have
agreed for long enough, the user may decide to let it set the seed (user,
2026-11-29).

noise_rel (definition of the 2026-11-11 seeding analysis,
eval/3odor_intake_2026-11/redteam/pass_all.py, ported line for line):
  - the 1000 frames around the middle of the movie (all of them if fewer);
  - per pixel, frame-to-frame noise = median |frame difference| / 0.6745 / sqrt(2);
  - noise = median of that over the field, 24-px border excluded;
  - range = 99th minus 1st percentile of those frames' mean image, same interior;
  - noise_rel = noise / range.
Calibration: the 11-11 table (eval/3odor_intake_2026-11/redteam/c6_sessions.tsv),
111 cohort-5 vCA1 AVG5x movies, 8-bit, 512 x 512.  Bright sessions 0.05-0.15,
dim 0.19-0.35; the 11 sessions at >= 0.19 are all 3odor (5 of the 10 dim-noted,
all 6 pnb99 sessions after the lens cleaning); 0.165-0.19 holds three sessions
with mixed outcomes (eval/cohort5_2026-09/LOG.md, 2026-11-29).  Resolution: on
8-bit movies each pixel's median |difference| is a whole number, so the noise
comes in steps of 1 / 0.6745 / sqrt(2) = 1.048 gray levels (all 111 cached
values are whole steps); near the cut one step moves noise_rel by about 0.012,
and 101326-pnb99 (0.192) and 090526-pnb105 (0.178) are one step apart.  The number
depends on how the movie was averaged and converted to 8 bit, so a new prep or a
new conversion needs the cut re-checked before the flag means anything.

Configured per area in its config module:
  NOISE_FLAG_CUT       flag a session as dim at noise_rel >= this (absent = the
                       watcher does no check at all);
  NOISE_FLAG_DIM_SEED  the min_corr the flag would suggest for a dim session
                       (default 0.60).  A run counts as a hand "dim" call when its
                       final min_corr is at or below this value.

Uses:
  watcher.py      watcher_hook() runs after the parameters are final and before the
                  full CNMFe run: writes <session>/noise_flag.json and logs one
                  [NOISE] line.  Any failure is logged and the run continues.
  CLI, read-only  python noise_flag.py --area vCA1 <tif | folder of tifs> ...
                    noise_rel, flag and the seed param_overrides.json would give,
                    e.g. on a staging folder before anything is staged.
                  python noise_flag.py --area vCA1 --summary
                    every noise_flag.json under the area's DATA_ROOT: flag against
                    the seed each run used, disagreements listed.
"""
import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

FLAG_FILE = "noise_flag.json"
BORDER = 24
N_FRAMES = 1000
DEFAULT_DIM_SEED = 0.60
AREA_CONFIGS = {"BLA": "config", "vCA1": "config_vCA1", "DG_AL": "config_DG_AL"}


# ---------------------------------------------------------------- measurement
def _middle_frames(tif):
    """(frames as stored, total frame count, first frame index) of the middle block."""
    mm = None
    try:
        mm = tifffile.memmap(str(tif), mode="r")
    except Exception:
        mm = None
    if mm is not None:
        if mm.ndim != 3:
            raise ValueError(f"not a movie: shape {mm.shape}")
        nf = mm.shape[0]
        st = max(0, nf // 2 - N_FRAMES // 2)
        return np.asarray(mm[st:st + min(N_FRAMES, nf - st)]), nf, st
    with tifffile.TiffFile(str(tif)) as tf:
        nf = len(tf.pages)
        st = max(0, nf // 2 - N_FRAMES // 2)
        B = tf.asarray(key=range(st, st + min(N_FRAMES, nf - st)))
    if B.ndim != 3:
        raise ValueError(f"not a movie: shape {B.shape}")
    return B, nf, st


def measure(tif):
    """noise_rel of one movie, plus what it was computed from."""
    t0 = time.time()
    raw, nf, st = _middle_frames(tif)
    if raw.shape[0] < 2 or min(raw.shape[1:]) <= 2 * BORDER:
        raise ValueError(f"too small for the measure: {raw.shape} (needs >= 2 frames and > {2 * BORDER} px)")
    dtype, shape = str(raw.dtype), tuple(int(x) for x in raw.shape[1:])
    B = raw.astype(np.float32)
    del raw
    bm = B.mean(0)
    d = np.median(np.abs(np.diff(B, axis=0)), axis=0) / 0.6745 / np.sqrt(2)
    noise = float(np.median(d[BORDER:-BORDER, BORDER:-BORDER]))
    rng = float(np.percentile(bm[BORDER:-BORDER, BORDER:-BORDER], 99)
                - np.percentile(bm[BORDER:-BORDER, BORDER:-BORDER], 1))
    noise_rel = noise / rng if rng > 0 else float("nan")
    return {"noise_rel": noise_rel, "noise": noise, "range_p1_p99": rng,
            "frames_total": int(nf), "frames_used": [int(st), int(st + B.shape[0])],
            "dtype": dtype, "shape": list(shape),
            "calibrated_layout": dtype == "uint8" and shape == (512, 512),
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- calls
def flag_of(noise_rel, cut):
    """'dim', 'bright', or 'none' (no number)."""
    if noise_rel is None or not np.isfinite(noise_rel):
        return "none"
    return "dim" if noise_rel >= cut else "bright"


def agrees(flag, min_corr, dim_seed):
    """True / False against the hand call (min_corr <= dim_seed = dim), None if either is missing."""
    if flag == "none" or min_corr is None:
        return None
    return (flag == "dim") == (float(min_corr) <= dim_seed + 1e-9)


def override_seed(session_name):
    """(min_corr, source) that param_overrides.json gives this session; (None, 'estimate') if none."""
    import params
    animal = params.parse_animal_id(session_name)
    entry = params.load_param_overrides().get(animal, {}) if animal else {}
    sess = entry.get("sessions", {}).get(session_name, {})
    if "min_corr" in sess:
        return sess["min_corr"], "session override"
    if "min_corr" in entry:
        return entry["min_corr"], "animal override"
    return None, "estimate"


def describe(rec):
    """One ASCII line for logs."""
    m = rec["measure"]
    if rec["flag"] == "dim":
        call = f"DIM, would suggest min_corr {rec['dim_seed']:.2f}"
    elif rec["flag"] == "bright":
        call = "bright"
    else:
        call = "no call"
    used = rec["min_corr_used"]
    run = f"min_corr {used} ({rec['seed_source']})" if used is not None else "min_corr unknown"
    a = rec["agrees"]
    verdict = "AGREES" if a else ("DISAGREES (advisory only; the run keeps the hand-set value)"
                                  if a is False else "not comparable")
    layout = "" if m["calibrated_layout"] else f" [layout {m['dtype']} {m['shape']}: cut not calibrated for it]"
    return (f"noise_rel {m['noise_rel']:.3f} (cut {rec['cut']:.2f}) -> {call} | "
            f"this run: {run} | {verdict}{layout}")


def find_tif(session_dir, session_name):
    p = session_dir / (session_name + ".tif")
    if p.exists():
        return p
    for pat in ("*.tif", "*.tiff"):
        hits = sorted(session_dir.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no .tif in {session_dir}")


def watcher_hook(cfg, session_name, session_dir, params, log):
    """Advisory check for one session; returns the record or None.  Never raises."""
    cut = getattr(cfg, "NOISE_FLAG_CUT", None)
    if cut is None:
        return None
    try:
        cut = float(cut)
        dim_seed = float(getattr(cfg, "NOISE_FLAG_DIM_SEED", DEFAULT_DIM_SEED))
        session_dir = Path(session_dir)
        tif = find_tif(session_dir, session_name)
        m = measure(tif)
        used = params.get("min_corr") if params else None
        ov_val, ov_src = override_seed(session_name)
        if used is not None and ov_val is not None and abs(float(ov_val) - float(used)) < 1e-9:
            source = ov_src
        else:
            source = "estimate or other"
        flag = flag_of(m["noise_rel"], cut)
        rec = {"session": session_name, "tif": tif.name,
               "measured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "measure": m, "cut": cut, "dim_seed": dim_seed, "flag": flag,
               "min_corr_used": used, "seed_source": source,
               "agrees": agrees(flag, used, dim_seed),
               "note": "advisory only (noise_flag.py); no parameter was changed by this check"}
        tmp = session_dir / (FLAG_FILE + ".tmp")
        tmp.write_text(json.dumps(rec, indent=1), encoding="ascii")
        os.replace(tmp, session_dir / FLAG_FILE)
        log(f"  [NOISE] {describe(rec)}")
        return rec
    except Exception as e:
        log(f"  [NOISE] advisory check failed, the run continues: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------- CLI
def _tifs(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() in (".tif", ".tiff"))
        elif p.is_file():
            out.append(p)
        else:
            print(f"  skip (not found): {p}")
    return out


def _stem(p):
    s = p.name
    for suf in (".tif", ".tiff"):
        if s.lower().endswith(suf):
            return s[: -len(suf)]
    return s


def cli_check(paths, cut, dim_seed):
    tifs = _tifs(paths)
    print(f"{len(tifs)} movie(s); cut {cut:.2f}, dim seed {dim_seed:.2f}; read-only")
    print(f"  {'session':52s} {'noise_rel':>9s}  {'flag':6s}  {'param_overrides seed':28s}  call")
    n = {"agree": 0, "disagree": 0, "other": 0}
    for t in tifs:
        name = _stem(t)
        try:
            m = measure(t)
        except Exception as e:
            print(f"  {name:52s} FAILED {type(e).__name__}: {e}")
            n["other"] += 1
            continue
        flag = flag_of(m["noise_rel"], cut)
        val, src = override_seed(name)
        a = agrees(flag, val, dim_seed)
        key = "agree" if a else ("disagree" if a is False else "other")
        n[key] += 1
        seed = f"{val} ({src})" if val is not None else "none (estimated at run time)"
        lay = "" if m["calibrated_layout"] else f"  [layout {m['dtype']} {m['shape']}]"
        print(f"  {name:52s} {m['noise_rel']:9.3f}  {flag:6s}  {seed:28s}  "
              f"{'AGREES' if a else ('DISAGREES' if a is False else '-')}{lay}")
    print(f"agree {n['agree']}, disagree {n['disagree']}, not comparable / failed {n['other']}")
    return 0


def cli_summary(root):
    recs = []
    for f in sorted(Path(root).rglob(FLAG_FILE)):
        if any(part.startswith(".") for part in f.relative_to(root).parts[:-1]):
            continue
        try:
            recs.append((f.parent, json.loads(f.read_text(encoding="utf-8", errors="replace"))))
        except Exception as e:
            print(f"  unreadable: {f}: {e}")
    print(f"{len(recs)} {FLAG_FILE} under {root}")
    n = {True: 0, False: 0, None: 0}
    for sd, r in recs:
        n[r.get("agrees")] += 1
    print(f"agree {n[True]}, disagree {n[False]}, not comparable {n[None]}")
    for sd, r in recs:
        if r.get("agrees") is False:
            print(f"  DISAGREES  {sd.parent.name}/{sd.name}: noise_rel {r['measure']['noise_rel']:.3f} "
                  f"flag {r['flag']}, run at min_corr {r['min_corr_used']} ({r['seed_source']})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Advisory dim-session flag (read-only CLI).")
    ap.add_argument("paths", nargs="*", help="tif files or folders of tifs")
    ap.add_argument("--area", required=True, choices=sorted(AREA_CONFIGS))
    ap.add_argument("--summary", action="store_true", help="tally noise_flag.json files under the area")
    ap.add_argument("--root", type=Path, default=None, help="(with --summary) folder to scan instead of DATA_ROOT")
    ap.add_argument("--cut", type=float, default=None, help="override the area's NOISE_FLAG_CUT")
    a = ap.parse_args(argv)
    cfg = importlib.import_module(AREA_CONFIGS[a.area])
    if a.summary:
        return cli_summary(a.root if a.root is not None else cfg.DATA_ROOT)
    if not a.paths:
        ap.error("give tif files or folders, or --summary")
    cut = a.cut if a.cut is not None else getattr(cfg, "NOISE_FLAG_CUT", None)
    if cut is None:
        ap.error(f"{a.area} has no NOISE_FLAG_CUT; pass --cut to measure anyway")
    return cli_check(a.paths, float(cut), float(getattr(cfg, "NOISE_FLAG_DIM_SEED", DEFAULT_DIM_SEED)))


if __name__ == "__main__":
    sys.exit(main())
