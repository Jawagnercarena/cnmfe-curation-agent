"""Red team 2026-12: is what the window SHOWS after a split or a trim what
MATLAB then produces?

Uses a finished real-MATLAB run in which the request after the edited pass was
written before any update (the earlier session's phase3 run with spec_b:
pass 1 -> 'Intermediate Update: Skip' -> merge request 4).  READ-ONLY on that
run folder.  The window's own model (model.ReviewModel: current_fp,
split_parts) is given the edits of reply 1; its footprints are compared with
the columns MATLAB exported in state 4.

Usage: preview_vs_matlab.py <.review_ui folder> <seq of the edited pass> <seq of the next state>
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import orient, protocol  # noqa: E402
from review_ui.model import ReviewModel  # noqa: E402

d, s0, s1 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
st0, st1 = protocol.load_state(d, s0), protocol.load_state(d, s1)
rep = sio.loadmat(str(protocol.rep_path(d, s0)))
splits, trims = protocol.read_reply_edits(rep, st0["d1"], st0["d2"])
n_review = st0["K"]
sess = protocol.state_to_session(st0, d.parent, np.arange(1, n_review + 1), n_review)
m = ReviewModel(sess)
pos = {int(i): k for k, i in enumerate(st0["ids"])}
for ident, mask in trims.items():                 # the order between trims and splits must not matter
    m.add_edit("trim", pos[ident], mask)
for ident, mask in splits:
    m.add_edit("split", pos[ident], mask)
after = orient.fcols_to_images(st1["A"].toarray(), st1["d1"], st1["d2"])
pos1 = {int(i): k for k, i in enumerate(st1["ids"])}
dele = set(np.asarray(rep["del_ids"], np.int64).ravel().tolist())
print(f"pass {s0}: {len(splits)} split(s) of ids {[i for i, _ in splits]}, trims of ids {sorted(trims)}, "
      f"deletes {sorted(dele)}; next exported set: request {s1}, K {st1['K']}")
worst = 0.0
new_id = n_review + 1
for ident in sorted({i for i, _ in splits} | set(trims)):
    k = pos[ident]
    if ident in dele:
        print(f"  id {ident}: deleted in the same pass (nothing left to compare)")
    else:
        dd = float(np.abs(m.current_fp(k) - after[pos1[ident]]).max())
        worst = max(worst, dd)
        print(f"  id {ident} ({m.edit_text(k)}): window's footprint after the pass vs MATLAB's: max |diff| {dd:.3g} "
              f"(max value {float(after[pos1[ident]].max()):.3g})")
order = [i for i, _ in splits]
parts_of = {}
for ident in order:
    parts_of.setdefault(ident, list(m.split_parts(pos[ident])))
for ident in order:
    part = parts_of[ident].pop(0)
    dd = float(np.abs(part - after[pos1[new_id]]).max())
    worst = max(worst, dd)
    print(f"  new neuron id {new_id} (split off id {ident}): window's part vs MATLAB's column: max |diff| {dd:.3g}")
    new_id += 1
untouched = [i for i in st0["ids"].tolist() if i in pos1 and i not in trims and i not in order]
du = max(float(np.abs(sess.footprints[pos[i]] - after[pos1[i]]).max()) for i in untouched)
print(f"  {len(untouched)} untouched neurons: max |diff| {du:.3g}")
print("RESULT:", "the previews equal MATLAB's footprints" if max(worst, du) < 1e-5 else "DIFFERENCE")
