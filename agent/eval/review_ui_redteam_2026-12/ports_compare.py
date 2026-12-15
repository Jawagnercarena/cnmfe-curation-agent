"""Red team 2026-12: the window's Python ports against MATLAB's own answers.

  ports_ref.m (scratch, MATLAB R2023b) wrote, for the non-square mini session:
  find_trace_transients(C(k,:), 5, 10), get_contours(0.8), estCenter(), and
  A / C as MATLAB holds them.  Here the same inputs go through
  agent/review_ui/stats.py and contours.py.

  Also: which row of C_df.txt the save really zeroed in two finished mini runs,
  against stats.zeroed_by_save (the window's "the save would zero this cell").

Usage: ports_compare.py <ports_ref.mat> <finished run folder> [<finished run folder> ...]
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import contours as CT  # noqa: E402
from review_ui import orient  # noqa: E402
from review_ui import stats as S  # noqa: E402

ref = sio.loadmat(sys.argv[1])
d1, d2 = int(ref["d1"].ravel()[0]), int(ref["d2"].ravel()[0])
A = np.asarray(ref["A"].todense())
C = np.asarray(ref["C"], np.float64)
K = A.shape[1]
imgs = orient.fcols_to_images(A, d1, d2)
print(f"reference: {K} neurons, frame {d1} x {d2}, {C.shape[1]} frames")

# 1. transients
bad = 0
first_same = 0
for k in range(K):
    pk_m = np.asarray(ref["peaks"][k, 0]).ravel().astype(int) - 1
    on_m = np.asarray(ref["onsets"][k, 0]).ravel().astype(int) - 1
    pk_p, on_p = S.find_trace_transients(C[k], 5, 10)
    if not (np.array_equal(pk_m, pk_p) and np.array_equal(on_m, on_p)):
        bad += 1
    pk8, _ = S.find_trace_transients(C[k], 8, 10)
    first_same += int(np.array_equal(pk8[:len(pk_m)], pk_m))
print(f"1. find_trace_transients (k 5, minsep 10): peaks and onsets equal MATLAB's for {K - bad} of {K} "
      f"neurons; the window's own list (k 8) starts with MATLAB's five for {first_same} of {K}")

# 2. centres
ctr = np.asarray(ref["ctr"], np.float64) - 1.0           # (row, col), 0-based
cen = S.centroids(imgs)
print(f"2. centre of mass: largest |difference| to estCenter over all neurons {np.nanmax(np.abs(cen - ctr)):.2e} px")

# 3. the 80%-energy outline
worst, areas = 0.0, []
n_none = 0
for k in range(K):
    cm = np.asarray(ref["Coor"][k, 0], np.float64)        # 2 x n: x (col), y (row), 1-based
    con = CT.footprint_contour(imgs[k])
    if con is None or cm.size == 0:
        n_none += 1
        continue
    ok = (cm[0] >= 1) & (cm[0] <= d2) & (cm[1] >= 1) & (cm[1] <= d1)
    xm, ym = cm[0, ok] - 1.0, cm[1, ok] - 1.0
    # distance of every MATLAB outline point to the nearest point of the window's outline
    dd = np.sqrt((ym[:, None] - con[None, :, 0]) ** 2 + (xm[:, None] - con[None, :, 1]) ** 2).min(axis=1)
    worst = max(worst, float(np.percentile(dd, 95)))
    areas.append((float(np.median(dd)), float(np.percentile(dd, 95))))
areas = np.array(areas)
print(f"3. 80%-energy outline: {len(areas)} neurons compared ({n_none} without an outline on one side); "
      f"distance from MATLAB's outline points to the window's outline: median over neurons of the "
      f"median {np.median(areas[:, 0]):.2f} px, of the 95th percentile {np.median(areas[:, 1]):.2f} px, "
      f"worst 95th percentile {worst:.2f} px")

# 4. the row the save zeroes in C_df.txt
for run in sys.argv[2:]:
    run = Path(run)
    cdf = np.loadtxt(run / "C_df.txt")
    Af = np.loadtxt(run / "A.txt")                         # pixels x K, 5 significant digits
    zero_rows = np.flatnonzero(~cdf.any(axis=1))
    lab = sio.loadmat(str(run / "spatial_footprints.mat"))["spatial_footprints"]
    fp = np.asarray(lab, np.float64)                       # K x d1 x d2 as MATLAB saved it
    A_hat, _ = S.unit_footprints(fp.reshape(fp.shape[0], -1))
    guess = S.zeroed_by_save(A_hat)
    print(f"4. {run.parent.name}: C_df.txt has {cdf.shape[0]} rows; all-zero rows (0-based): "
          f"{zero_rows.tolist()}; stats.zeroed_by_save says {guess}  -> "
          + ("ok" if zero_rows.tolist() == [guess] else "MISMATCH"))
