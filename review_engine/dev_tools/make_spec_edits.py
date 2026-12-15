"""Scratch tool: write the scripted review used to compare the MATLAB front end
with the review window on the mini session -- once in the window's form
(spec_b.json) and once in the form the MATLAB test doubles read
(spec_b_matlab.json).  The outlines are rectangles cut from each footprint's
bounding box in the first pass of an earlier run of the same mini session.
Usage: make_spec.py <agent_dir> <.review_ui folder holding state_0001.mat> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

agent, ui, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, agent)
from review_ui import orient, protocol  # noqa: E402

st = protocol.load_state(ui, 1)
d1, d2 = st["d1"], st["d2"]
imgs = orient.fcols_to_images(st["A"].toarray(), d1, d2)
print(f"first pass: {st['K']} neurons, frame {d1} x {d2}")


def bbox(pos):
    rr, cc = np.nonzero(imgs[pos - 1] > 0)
    return int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1


def share(pos, box, of=None):
    fp = imgs[pos - 1] if of is None else of
    r0, r1, c0, c1 = box
    return float(fp[r0:r1, c0:c1].sum() / fp.sum())


r0, r1, c0, c1 = bbox(2)
w = c1 - c0
s2a = [r0, r1, c0, c0 + w // 3]                 # left third of neuron 2
s2b = [r0, r1, c1 - w // 3, c1]                 # right third of what is left
r0, r1, c0, c1 = bbox(6)
s6 = [r0, r0 + (r1 - r0) // 2, c0, c1]          # top half of neuron 6 (motion-deleted too)
r0, r1, c0, c1 = bbox(7)
s7 = [r0, r1, c0, c0 + (c1 - c0) // 2]          # left half of neuron 7 ...
t7 = [r0 + 9, r1 - 9, c0, c1]                   # ... which is trimmed top and bottom as well
r0, r1, c0, c1 = bbox(5)
t5 = [r0 + 4, r1 - 4, c0 + 4, c1 - 4]           # neuron 5 loses a 4 px rim
for name, pos, box in (("split 2a", 2, s2a), ("split 2b", 2, s2b), ("split 6", 6, s6),
                       ("split 7", 7, s7), ("trim 7", 7, t7), ("trim 5", 5, t5)):
    print(f"  {name}: neuron {pos} bbox {bbox(pos)}, outline {box}, "
          f"{100 * share(pos, box):.0f}% of the footprint's weight inside")
    assert 0.02 < share(pos, box) < 0.98, name

spec = {
    "answers": [["Intermediate Update", "Skip"], ["Pre-Video Merge", "Yes"],
                ["Video Review", "No, continue"], ["Manual Merge", "Skip"],
                ["Final Check", "Merge neurons"], ["Video Check", "Skip"],
                ["Final Check", "Save now"]],
    "passes": [{"del": [3, 10], "motion": [6],
                "split": [[2, s2a], [2, s2b], [6, s6], [7, s7]],
                "trim": [[5, t5], [7, t7]]},
               {"del": [2], "motion": [], "split": [], "trim": []}],
    "merges": [[[1, 4]], [[2, 3, 5]]],
}
(out / "spec_b.json").write_text(json.dumps(spec, indent=1))


def mbox(pos, box):
    r0, r1, c0, c1 = box
    return [pos, r0 + 1, r1, c0 + 1, c1]          # 1-based, inclusive


mspec = {"answers": spec["answers"],
         "passes": [{"del": p["del"], "motion": p["motion"],
                     "split": [mbox(pos, b) for pos, b in p["split"]],
                     "trim": [mbox(pos, b) for pos, b in p["trim"]]} for p in spec["passes"]],
         "merges_m": [{"groups": [{"pos": g} for g in step]} for step in spec["merges"]]}
(out / "spec_b_matlab.json").write_text(json.dumps(mspec, indent=1))
print("wrote", out / "spec_b.json", "and", out / "spec_b_matlab.json")
