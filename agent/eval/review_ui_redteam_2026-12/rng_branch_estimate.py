"""Red team 2026-12: how many cells of a REAL session would take the random
branch of deconvolveCa/functions/estimate_time_constant.m (lines 62-64)?

ESTIMATE, not a MATLAB measurement: a Python port of the AR(1) estimate
(the sessions' deconvolution is type 'ar1'), applied to the saved C_raw.txt.
READ-ONLY on DATA_PARENT.

    sn  = GetSn(y)                    Welch PSD, 0.25-0.5 of the sampling rate, exp(mean(log))
    xc  = xcov(y, 6, 'biased')
    A   = [c0 - sn^2, c1, ..., c5]'   rhs = [c1, ..., c6]'
    g   = pinv(A) * rhs
    |g| > 1   -> the order is raised; for 'ar1' deconvolveCa then returns zeros
    g  < 0    -> g = 0.15 + 0.001 * randn      <-- the unseeded random number

The trace MATLAB hands to the estimator inside an update is the re-estimated
raw trace of that moment, not the saved one, so this says how common such
traces are, not which cells of a given update draw.

Usage: rng_branch_estimate.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_config import DATA_PARENT  # noqa: E402


def get_sn(y):
    n = len(y)
    seg = int(n // 4.5)
    nfft = max(256, 1 << int(np.ceil(np.log2(seg))))
    ff, psd = welch(y, fs=1.0, window="hamming", nperseg=seg, noverlap=seg // 2, nfft=nfft,
                    detrend=False, scaling="density")
    sel = (ff >= 0.25) & (ff <= 0.5)
    return float(np.sqrt(np.exp(np.mean(np.log(psd[sel] / 2.0)))))


def ar1(y):
    y = np.asarray(y, np.float64)
    sn = get_sn(y)
    yc = y - y.mean()
    n = len(yc)
    c = np.array([float(yc[k:] @ yc[:n - k]) / n for k in range(7)])
    A = c[:6].copy()
    A[0] -= sn * sn
    rhs = c[1:7]
    return float(A @ rhs / (A @ A))


def load_rows(path):
    return pd.read_csv(path, sep=" ", header=None, dtype=np.float64).to_numpy()


def report(label, C):
    g = np.array([ar1(r) for r in C if np.isfinite(r).all() and r.std() > 0])
    neg = int(((g < 0) & (g > -1)).sum())
    big = int((np.abs(g) > 1).sum())
    print(f"{label}: {len(g)} traces; g < 0 (random draw): {neg} = {100 * neg / max(len(g), 1):.1f}%; "
          f"|g| > 1 (order raised, trace zeroed for ar1): {big}; median g {np.median(g):.3f}")
    return len(g), neg


tot = [0, 0]
tot_f = [0, 0]
pend = [DATA_PARENT / "vCA1" / "Block_Valence" / n for n in (
    "AVG5x-TSeries-091526-pnb106-235um-4z-000", "AVG5x-TSeries-091626-pnb104-510um-3z-000",
    "AVG5x-TSeries-091526-pnb102-486um-3z-000")]
print("PENDING sessions (C_raw.txt = every candidate of the headless run, junk included; "
      "the review set is the part the classifier did not reject):")
for sd in pend:
    f = sd / "C_raw.txt"
    if not f.is_file() or (sd / "labels.mat").is_file():
        print(f"  skipped {sd.name} (no C_raw.txt, or already reviewed)")
        continue
    C = load_rows(f)
    npz = np.load(sd / "candidate_features.npz", allow_pickle=False)
    auto = set(np.asarray(npz["auto_rejected"]).ravel().tolist()) if "auto_rejected" in npz.files else set()
    keep = [i for i in range(C.shape[0]) if i not in auto]
    n, k = report(f"  {sd.name[13:]} review set ({len(keep)} of {C.shape[0]})", C[keep])
    tot[0] += n
    tot[1] += k
print(f"  pending review sets together: {tot[1]} of {tot[0]} traces would draw = "
      f"{100 * tot[1] / max(tot[0], 1):.1f}%")
print("FINISHED sessions (C_raw.txt = the saved, kept neurons):")
done = [sd for task in sorted((DATA_PARENT / "vCA1").iterdir()) if task.is_dir() and not task.name.startswith(".")
        for sd in sorted(task.iterdir()) if (sd / "review_meta.txt").is_file() and (sd / "C_raw.txt").is_file()]
for sd in done[::4][:10]:
    C = load_rows(sd / "C_raw.txt")
    n, k = report(f"  {sd.name[13:]}", C)
    tot_f[0] += n
    tot_f[1] += k
print(f"  finished sessions together: {tot_f[1]} of {tot_f[0]} kept traces would draw = "
      f"{100 * tot_f[1] / max(tot_f[0], 1):.2f}%")
