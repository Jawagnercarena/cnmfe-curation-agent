"""Temp-dir test for noise_flag.py (advisory dim-session flag).

Synthetic tifs under one temp folder; the real data tree is never touched (the
only real file read is config/param_overrides.json, through params.py).

  1. measure() reproduces the 2026-11-11 definition (pass_all.py lines, inlined
     below as the reference) bit for bit, on a memory-mappable tif and on a
     compressed one (page-read fallback); it recovers a known noise / range.
  2. Short movies use every frame; movies too small for the 24-px border fail.
  3. watcher_hook(): no cut configured = no check, nothing written; dim / bright
     calls against hand seeds; the only file written is <session>/noise_flag.json
     (ASCII JSON, no .tmp left); a failure is logged and never raised.
  4. CLI check and --summary are read-only and count agreements right.
"""
import io
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import tifffile

import noise_flag as nf

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def reference(arr):
    """pass_all.py (eval/3odor_intake_2026-11/redteam) lines 116-122, verbatim logic."""
    nfr = arr.shape[0]
    st = max(0, nfr // 2 - 500)
    B = np.asarray(arr[st:st + min(1000, nfr - st)]).astype(np.float32)
    bm = B.mean(0)
    d = np.median(np.abs(np.diff(B, axis=0)), axis=0) / 0.6745 / np.sqrt(2)
    noise_u8 = float(np.median(d[24:-24, 24:-24]))
    rng = float(np.percentile(bm[24:-24, 24:-24], 99) - np.percentile(bm[24:-24, 24:-24], 1))
    return noise_u8 / rng if rng > 0 else float("nan")


def movie(n, size, lo, hi, sigma, seed):
    rs = np.random.default_rng(seed)
    base = np.linspace(lo, hi, size, dtype=np.float32)[None, :].repeat(size, 0)
    y = base[None] + rs.normal(0, sigma, (n, size, size)).astype(np.float32)
    return np.clip(np.round(y), 0, 255).astype(np.uint8), base


tmp = Path(tempfile.mkdtemp(prefix="noise_flag_"))
try:
    print("1. definition")
    bright, base = movie(1500, 128, 40, 200, 6.0, 1)
    p_mm = tmp / "bright_mm.tif"
    tifffile.imwrite(p_mm, bright, imagej=True)
    p_z = tmp / "bright_zlib.tif"
    tifffile.imwrite(p_z, bright, compression="zlib")
    ref = reference(bright)
    m1 = nf.measure(p_mm)
    m2 = nf.measure(p_z)
    check(m1["noise_rel"] == ref, f"memmap path = reference exactly ({m1['noise_rel']!r} vs {ref!r})")
    check(m2["noise_rel"] == ref, f"page-read fallback = reference exactly ({m2['noise_rel']!r})")
    check(m1["frames_used"] == [250, 1250] and m1["frames_total"] == 1500, f"middle 1000 frames {m1['frames_used']}")
    # 8-bit data: each pixel's median |difference| over 999 differences is a whole
    # number, so the noise comes in steps of 1 / 0.6745 / sqrt(2) = 1.048 gray levels
    # (true of the real movies too: all 111 cached values are whole steps).
    step = 1 / 0.6745 / np.sqrt(2)
    k = m1["noise"] / step
    check(abs(k - round(k)) < 1e-4, f"noise is a whole number of 1.048-level steps ({k:.4f})")
    check(abs(m1["noise"] - 6.0) <= step, f"noise within one step of the true sigma 6 ({m1['noise']:.3f})")
    true_rng = np.percentile(base[24:-24, 24:-24], 99) - np.percentile(base[24:-24, 24:-24], 1)
    check(abs(m1["range_p1_p99"] / true_rng - 1) < 0.02,
          f"range within 2% of the true p1-p99 range ({m1['range_p1_p99']:.2f} vs {true_rng:.2f})")
    check(m1["calibrated_layout"] is False and m1["dtype"] == "uint8", "128 px movie marked as not calibrated")

    print("2. edge cases")
    short, _ = movie(300, 128, 40, 200, 6.0, 2)
    p_s = tmp / "short.tif"
    tifffile.imwrite(p_s, short, imagej=True)
    ms = nf.measure(p_s)
    check(ms["frames_used"] == [0, 300] and ms["noise_rel"] == reference(short), "300-frame movie uses all frames")
    tiny, _ = movie(50, 40, 40, 200, 6.0, 3)
    p_t = tmp / "tiny.tif"
    tifffile.imwrite(p_t, tiny, imagej=True)
    try:
        nf.measure(p_t)
        check(False, "40 px movie raises")
    except ValueError:
        check(True, "40 px movie raises ValueError")

    print("3. watcher_hook")
    dim, _ = movie(1200, 128, 60, 180, 30.0, 4)
    cfg = SimpleNamespace(NOISE_FLAG_CUT=0.19, NOISE_FLAG_DIM_SEED=0.60)
    name_d = "AVG5x-TSeries-010101-zzq1-100um-3z-000"
    name_b = "AVG5x-TSeries-010201-zzq1-100um-3z-000"
    sd_d = tmp / "task" / name_d
    sd_b = tmp / "task" / name_b
    for sd, arr in ((sd_d, dim), (sd_b, bright)):
        sd.mkdir(parents=True)
        tifffile.imwrite(sd / (sd.name + ".tif"), arr, imagej=True)
    lines = []
    out = nf.watcher_hook(SimpleNamespace(), name_d, sd_d, {"min_corr": 0.6}, lines.append)
    check(out is None and not lines and not (sd_d / nf.FLAG_FILE).exists(), "no NOISE_FLAG_CUT: no check, nothing written")

    r = nf.watcher_hook(cfg, name_d, sd_d, {"min_corr": 0.6}, lines.append)
    check(r is not None and r["flag"] == "dim" and r["agrees"] is True,
          f"dim movie, run at 0.60: dim + AGREES (noise_rel {r and r['measure']['noise_rel']:.3f})")
    check(r["seed_source"] == "estimate or other", f"unknown animal -> source '{r['seed_source']}'")
    check("AGREES" in lines[-1] and "DIM" in lines[-1], f"log line: {lines[-1].strip()}")
    r = nf.watcher_hook(cfg, name_d, sd_d, {"min_corr": 0.7}, lines.append)
    check(r["agrees"] is False and "DISAGREES" in lines[-1], "dim movie, run at 0.70: DISAGREES")
    r = nf.watcher_hook(cfg, name_d, sd_d, {"min_corr": 0.575}, lines.append)
    check(r["agrees"] is True, "dim movie, run at 0.575: AGREES (at or below the dim seed)")
    r = nf.watcher_hook(cfg, name_b, sd_b, {"min_corr": 0.7}, lines.append)
    check(r["flag"] == "bright" and r["agrees"] is True, "bright movie, run at 0.70: bright + AGREES")
    r = nf.watcher_hook(cfg, name_b, sd_b, {"min_corr": 0.6}, lines.append)
    check(r["agrees"] is False, "bright movie, run at 0.60: DISAGREES")
    for sd in (sd_d, sd_b):
        names = sorted(p.name for p in sd.iterdir())
        check(names == sorted([sd.name + ".tif", nf.FLAG_FILE]), f"{sd.name[-26:]}: only the tif + {nf.FLAG_FILE} ({names})")
        raw = (sd / nf.FLAG_FILE).read_bytes()
        check(all(b < 128 for b in raw) and json.loads(raw)["session"] == sd.name, "flag file is ASCII JSON")
    check(all(all(ord(c) < 128 for c in ln) for ln in lines), "every log line is ASCII")

    empty = tmp / "task" / "AVG5x-TSeries-010301-zzq1-100um-3z-000"
    empty.mkdir()
    n0 = len(lines)
    r = nf.watcher_hook(cfg, empty.name, empty, {"min_corr": 0.7}, lines.append)
    check(r is None and len(lines) == n0 + 1 and "failed" in lines[-1] and not any(empty.iterdir()),
          "no tif: logged, not raised, nothing written")
    bad = tmp / "task" / "AVG5x-TSeries-010401-zzq1-100um-3z-000"
    bad.mkdir()
    (bad / (bad.name + ".tif")).write_bytes(b"not a tif")
    r = nf.watcher_hook(cfg, bad.name, bad, {"min_corr": 0.7}, lines.append)
    check(r is None and "failed" in lines[-1] and sorted(p.name for p in bad.iterdir()) == [bad.name + ".tif"],
          "corrupt tif: logged, not raised, nothing written")

    print("4. CLI")
    before = sorted(str(p) for p in tmp.rglob("*"))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = nf.main(["--area", "vCA1", "--cut", "0.19", str(sd_d), str(sd_b / (sd_b.name + ".tif"))])
    txt = buf.getvalue()
    check(rc == 0 and "2 movie(s)" in txt, "CLI check on a folder + a file")
    check("estimated at run time" in txt, "CLI reports 'no override' for an unknown animal")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = nf.main(["--area", "vCA1", "--summary", "--root", str(tmp)])
    txt = buf.getvalue()
    check(rc == 0 and "2 noise_flag.json" in txt, "summary finds the 2 flag files")
    check("agree 1, disagree 1" in txt and ("DISAGREES  task/" + name_b) in txt,
          "summary: last records are dim@0.575 (agrees) and bright@0.60 (disagrees, listed)")
    after = sorted(str(p) for p in tmp.rglob("*"))
    check(before == after, "CLI wrote nothing")

    print("5. source")
    src = (Path(__file__).resolve().parent / "noise_flag.py").read_bytes()
    check(all(b < 128 for b in src), "noise_flag.py is ASCII")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print()
print("FAILED: %d" % len(fails) if fails else "ALL PASSED")
sys.exit(1 if fails else 0)
