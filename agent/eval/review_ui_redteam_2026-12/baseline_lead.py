"""Red team 2026-12: the open lead "some of the baseline trace computation was a
little strange" (Julian, 2026-12-13, after a --fake run on 091526-pnb106 with
edits).  READ-ONLY on the session folder: it loads the session's files the way
the viewer does and computes, without any window, what the trace panels would
plot.  Nothing is written into the session folder.

1  Where the window's zero line is.  MATLAB's viewers plot C_raw * max(A): zero
   is CNMF-E's own baseline.  The window's default unit plots
   (trace - median of the smoothed C_raw) / noise.  The denoised trace C is 0
   at rest, so it sits at  -median / noise  on that axis.
2  The merge screen: every picked trace minus ITS OWN median, over ITS OWN
   noise.  For the suggested pairs: how far apart do two traces of one cell end
   up at rest and at their peaks?
3  The stand-in engine (--fake) after a merge: what the next pass shows for the
   merged cell (fake_engine.FakeEngine.merge, lines 223-236: C_raw <- fitted
   trace, S <- the same raw trace, C left as it was; no update follows).

Usage: baseline_lead.py [session folder]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_config import DATA_PARENT  # noqa: E402
from review_ui import stats as S  # noqa: E402
from review_ui.session_files import load_session  # noqa: E402

sd = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    DATA_PARENT / "vCA1" / "Block_Valence" / "AVG5x-TSeries-091526-pnb106-235um-4z-000")
sess = load_session(sd)
K = sess.K
print(f"{sd.name}: {K} review candidates, {sess.T} frames")
ev = [S.detect_events(sess.C_raw[k]) for k in range(K)]
base = np.array([e["base"] for e in ev])
sig = np.array([e["sigma"] for e in ev])
off = base / sig                                     # zero line above CNMF-E's baseline, in noise SD
c_floor = np.array([np.percentile(sess.C[k], 5) for k in range(K)])
print("\n1. default trace units (noise SD above the trace median)")
print(f"   the window's zero line sits above CNMF-E's baseline by: median {np.median(off):.2f} SD, "
      f"90th percentile {np.percentile(off, 90):.2f} SD, largest {off.max():.2f} SD "
      f"(candidate #{int(sess.cand_no[int(off.argmax())])})")
print(f"   so the denoised trace at rest (C = 0) is drawn BELOW the zero line by that much; "
      f"cells where it is more than 1 SD below: {int((off > 1).sum())} of {K}, more than 2 SD: "
      f"{int((off > 2).sum())}")
frac_active = np.array([(sess.C[k] > 0.5 * sig[k]).mean() for k in range(K)])
big = np.argsort(-off)[:5]
for k in big:
    print(f"     #{int(sess.cand_no[k]):3d}: zero line {off[k]:.2f} SD above baseline; denoised trace above "
          f"0.5 SD in {100 * frac_active[k]:.0f}% of frames; 5th percentile of C = {c_floor[k]:.3f}")

print("\n2. merge screen (each picked trace: minus its own median, over its own noise)")
cents = S.centroids(sess.footprints)
masks = S.overlap_masks(sess.footprints)
neigh = S.neighbour_table(cents, masks, sess.C_raw)
pairs = sorted({(min(a, e["j"]), max(a, e["j"])) for a in range(K) for e in neigh[a] if e["merge"]})
print(f"   suggested pairs (overlap >= 0.30 and r >= 0.70): {len(pairs)}")
for a, b in pairs:
    ya = (sess.C_raw[a] - base[a]) / sig[a]
    yb = (sess.C_raw[b] - base[b]) / sig[b]
    r = float(np.corrcoef(sess.C_raw[a], sess.C_raw[b])[0, 1])
    # the MATLAB merge figure: each trace divided by its own maximum, nothing subtracted
    ma, mb = sess.C_raw[a] / sess.C_raw[a].max(), sess.C_raw[b] / sess.C_raw[b].max()
    print(f"   #{int(sess.cand_no[a])} + #{int(sess.cand_no[b])} (r {r:.2f}): window peaks {ya.max():.0f} vs "
          f"{yb.max():.0f} SD (ratio {ya.max() / yb.max():.2f}); resting level of the denoised trace "
          f"{-off[a]:.2f} vs {-off[b]:.2f} SD; MATLAB figure (trace / its max): both peak at 1.00, "
          f"median level {np.median(ma):.3f} vs {np.median(mb):.3f}")

print("\n3. the stand-in engine after a merge (no MATLAB, nothing re-estimated)")
A = sess.footprints.reshape(K, -1).astype(np.float64)
for a, b in pairs[:3]:
    z = [e["z"].max() if len(e["z"]) else -1 for e in (ev[a], ev[b])]
    s, o = (a, b) if z[0] >= z[1] else (b, a)        # the window's survivor rule for a suggestion
    cols = [s, o]
    active = A[cols].sum(axis=0) > 0
    data = A[cols][:, active].T @ sess.C_raw[cols].astype(np.float64)
    ci = sess.C_raw[s].astype(np.float64).copy()
    for _ in range(10):
        ai = data @ ci / (ci @ ci)
        ci = ai @ data / (ai @ ai)
    e_new = S.detect_events(ci)
    old_S = sess.S[s]
    print(f"   merge #{int(sess.cand_no[s])} <- #{int(sess.cand_no[o])}: the next pass shows for the merged cell")
    print(f"     raw trace (grey): the fitted trace, noise {e_new['sigma']:.3f} (was {sig[s]:.3f}), "
          f"largest peak {(ci.max() - e_new['base']) / e_new['sigma']:.0f} SD (was {(sess.C_raw[s].max() - base[s]) / sig[s]:.0f})")
    print(f"     denoised trace (blue): the survivor's OLD one, never re-estimated: peak "
          f"{(sess.C[s].max() - e_new['base']) / e_new['sigma']:.0f} SD on the new axis; correlation with "
          f"the new raw trace {float(np.corrcoef(sess.C[s], ci)[0, 1]):.3f}")
    print(f"     S row (orange, under the trace): a copy of the RAW trace -- non-zero in "
          f"{100 * (ci != 0).mean():.0f}% of frames, negative in {100 * (ci < 0).mean():.0f}% "
          f"(before the merge: non-zero in {100 * (old_S != 0).mean():.1f}%, never negative). "
          f"Drawn scaled to its maximum, it is a second noisy trace along the bottom of the panel.")
