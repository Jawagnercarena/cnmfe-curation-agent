"""
Orientation tests for the review window (agent/review_ui/orient.py, movie.py).

Why these exist: a square frame hides a transposed movie or footprint from every
shape check, and this repo has shipped that bug before.  Everything runs on
synthetic data in a temp directory.

Run:  <PYTHON_EXE> agent/test_review_ui_orient.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from review_ui import orient, synth  # noqa: E402
from review_ui import stats as S  # noqa: E402
from review_ui.movie import Movie  # noqa: E402
from review_ui.session_files import load_session  # noqa: E402

fails = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


print("pixel order")
d1, d2 = 5, 7
img = np.arange(d1 * d2, dtype=float).reshape(d1, d2)
col = orient.images_to_fcols(img)
check(col.shape == (d1 * d2, 1), "images_to_fcols gives (pixels, N)")
check(col[1, 0] == img[1, 0] and col[d1, 0] == img[0, 1],
      "column-major: MATLAB index 2 is (row 2, col 1), index d1+1 is (row 1, col 2)")
check(np.array_equal(orient.fcols_to_images(col, d1, d2)[0], img),
      "fcols_to_images(images_to_fcols(x)) == x on a non-square frame")
mask = np.zeros((d1, d2), bool)
mask[1, 0] = mask[0, 1] = mask[4, 6] = True
idx = orient.mask_to_matlab_index(mask)
check(idx.tolist() == [2, d1 + 1, d1 * d2], f"mask -> 1-based column-major indices {idx.tolist()}")
check(np.array_equal(orient.matlab_index_to_mask(idx, d1, d2), mask), "index -> mask round trip")
try:
    orient.matlab_index_to_mask([0], d1, d2)
    check(False, "index 0 must be refused")
except ValueError:
    check(True, "index 0 is refused (MATLAB indices start at 1)")

with tempfile.TemporaryDirectory() as td:
    print("movie readers, non-square frame")
    sd, truth = synth.make_session(td, d1=40, d2=56, T=400, write_tif=True, write_mat=False,
                                   cells=[{"r": 10, "c": 40, "onsets": [50, 150, 250, 350], "amp": 6.0},
                                          {"r": 28, "c": 12, "onsets": [90, 200, 310], "amp": 6.0},
                                          {"r": 20, "c": 28, "onsets": [120, 260], "amp": 6.0}])
    mv = Movie(sd)
    check(mv.source == "tif" and (mv.T, mv.d1, mv.d2) == (400, 40, 56), "tif opened as (T, d1, d2)")
    check(np.array_equal(mv.frames(10, 14), truth["movie"][10:14]), "tif frames equal the truth")
    check(mv.frames(398, 500).shape == (2, 40, 56), "a range past the end is clipped")
    mv.close()

    sd2, truth2 = synth.make_session(td, name="AVG5x-TSeries-010126-syn2-100um-3z-000",
                                     d1=40, d2=56, T=120, write_tif=False, write_mat=True)
    mv2 = Movie(sd2)
    check(mv2.source == "mat" and (mv2.T, mv2.d1, mv2.d2) == (120, 40, 56),
          "movie .mat (MATLAB layout) opened as (T, d1, d2)")
    check(np.array_equal(mv2.frames(5, 9), truth2["movie"][5:9]),
          "movie .mat frames equal the truth (h5py frame transposed once, in orient)")
    mv2.close()

    print("event image sits on the footprint")
    sess = load_session(sd)
    mv = Movie(sd)
    pairs = []
    for k in range(sess.K):
        ev = S.detect_events(sess.C_raw[k])
        im, n = S.event_triggered_image(mv, ev["peaks"], ev["onsets"], (0, 40, 0, 56))
        pairs.append((im, sess.footprints[k]))
        r, rt = orient.orientation_evidence(im, sess.footprints[k])
        check(r > 0.8, f"cell {k}: event image vs footprint r = {r:.2f}")
    res = orient.check_orientation(pairs)
    check(res["ok"] is True, f"non-square session passes: {res['detail']}")
    mv.close()

    print("the guard on a square frame")
    cells = [{"r": 10, "c": 44, "onsets": [50, 150, 250, 350], "amp": 6.0},
             {"r": 40, "c": 14, "onsets": [90, 200, 310], "amp": 6.0},
             {"r": 22, "c": 50, "onsets": [120, 260], "amp": 6.0},
             {"r": 52, "c": 30, "onsets": [70, 230, 370], "amp": 6.0}]
    for flip, want in ((False, True), (True, False)):
        nm = f"AVG5x-TSeries-010126-sq{int(flip)}-100um-3z-000"
        sq, _ = synth.make_session(td, name=nm, d1=64, d2=64, T=400, cells=cells,
                                   transpose_movie=flip)
        s2 = load_session(sq)
        m2 = Movie(sq)
        pr = []
        for k in range(s2.K):
            ev = S.detect_events(s2.C_raw[k])
            im, n = S.event_triggered_image(m2, ev["peaks"], ev["onsets"], (0, 64, 0, 64))
            pr.append((im, s2.footprints[k]))
        res = orient.check_orientation(pr)
        m2.close()
        check(res["ok"] is want,
              f"{'transposed' if flip else 'correct'} square movie -> ok={res['ok']} ({res['detail']})")

    res = orient.check_orientation(pairs[:2])
    check(res["ok"] is None, "fewer than 3 cells: not determined, never a silent pass")

print(f"\nRESULT: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURE(S)'}")
sys.exit(1 if fails else 0)
