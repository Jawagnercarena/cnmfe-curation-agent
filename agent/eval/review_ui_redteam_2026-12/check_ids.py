"""Red team 2026-12: are the neuron ids the engine carries the TRUE ones?

Needs a run made with an instrumented engine root (make_inst_root.py): its log
has a "[order] ..." line for orderROIs and a "[delete] K=.. idx=.." line for
every Sources2D.delete call.  Every change of the column set goes through those
two (read in the sources: quickMerge, MergeNeighbors, trimSpatial,
compactSpatial, updateSpatial_endoscope, viewNeurons, the merge script), so the
true lineage of every column can be replayed from the log alone, without any
footprint matching:

    ids 1..N in review_neuron.mat's order
    [order] srt            ids = ids[srt]
    [delete] K=k idx=...   if k > len(ids): a split appended k - len(ids) new
                           columns just before (new ids, counted up);
                           then remove the listed columns

At every request that carries a state file (pass, merge) the replayed ids are
compared with the ids the engine exported (AcornReviewUI.sync / pass / merge).

Usage: check_ids.py <run .review_ui folder> [first_id_after_resume_note]
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from review_ui import protocol  # noqa: E402

d = Path(sys.argv[1])
logs = sorted(d.glob("engine_*.log"))
lines = []
for lg in logs:
    lines += lg.read_text(errors="replace").splitlines()


def vec(text):
    text = text.strip()
    if text.startswith("zeros"):
        return []
    return [int(v) for v in re.findall(r"-?\d+", text)]


ids = None
next_id = None
n_bad = n_req = 0
for ln in lines:
    m = re.match(r"\s*(\d+) neurons in the review set", ln)
    if m and ids is None:
        n = int(m.group(1))
        ids = list(range(1, n + 1))
        next_id = n + 1
    if ln.startswith("[order]"):
        srt = vec(ln[len("[order]"):])
        ids = [ids[i - 1] for i in srt]
    m = re.match(r"\[delete\] K=(\d+) idx=(.*)", ln)
    if m:
        k, idx = int(m.group(1)), vec(m.group(2))
        while len(ids) < k:                      # columns a split appended
            ids.append(next_id)
            next_id += 1
        if len(ids) != k:
            print(f"  REPLAY OUT OF STEP: log says K={k}, replay has {len(ids)}")
        ids = [v for j, v in enumerate(ids, 1) if j not in set(idx)]
    m = re.match(r"\s*\[review window\] (pass|merge step) (\d+) ", ln)
    if m and "waiting" in ln:
        seq = int(m.group(2))
        st = protocol.load_state(d, seq)
        got = st["ids"].tolist()
        n_req += 1
        same = got == ids
        wrong = [(j + 1, t, g) for j, (t, g) in enumerate(zip(ids, got)) if t != g]
        print(f"request {seq:04d} ({m.group(1)}): K {len(got)} (replay {len(ids)}); ids equal the "
              f"true lineage: {same}" + ("" if same else f"; {len(wrong)} column(s) differ"))
        low = [(j + 1, got[j], round(float(st['sim'][j]), 3)) for j in range(len(got))
               if st["sim"][j] < 0.6]
        if low:
            print(f"     columns with sim < 0.6 (column, id, sim): {low}")
        for col, t, g in wrong[:12]:
            print(f"     column {col}: true id {t}, engine id {g}, sim {float(st['sim'][col - 1]):.3f}")
        n_bad += 0 if same else 1
print(f"RESULT: {n_req} request(s) with a neuron set; {n_bad} with at least one wrong id")
