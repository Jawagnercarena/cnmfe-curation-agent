"""Red team 2026-12: the similarity value the engine exports with every neuron
(AcornReviewUI.sync) against the true cosine between each column and the column
with the same id in the previously exported set.  Read-only.
Usage: sim_check.py <run .review_ui folder>
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import protocol
d = Path(sys.argv[1])
prev = None
for seq in protocol.list_requests(d):
    if not protocol.state_path(d, seq).is_file():
        continue
    st = protocol.load_state(d, seq)
    req = protocol.read_request(d, seq)
    line = f"request {seq:04d} {req['kind']:5s} K {st['K']:3d}: sim min {st['sim'].min():.6f}, max {st['sim'].max():.6f}, values below 1-1e-9: {int((st['sim'] < 1 - 1e-9).sum())}"
    if prev is not None:
        # true cosine similarity of each column to the column with the same id in the previous exported set
        A0, A1 = prev["A"].toarray(), st["A"].toarray()
        idx0 = {int(i): j for j, i in enumerate(prev["ids"])}
        cs = []
        for j, i in enumerate(st["ids"]):
            if int(i) in idx0:
                a, b = A0[:, idx0[int(i)]], A1[:, j]
                den = np.linalg.norm(a) * np.linalg.norm(b)
                cs.append(float(a @ b / den) if den > 0 else np.nan)
        cs = np.array(cs)
        line += f" | true cosine to the same id in the previous exported set: min {np.nanmin(cs):.3f}, below 0.999: {int((cs < 0.999).sum())}, below 0.60: {int((cs < 0.60).sum())}"
    print(line)
    prev = st
