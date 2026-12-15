"""Red team 2026-12: neuron ids after a review started in the MATLAB front end
(run r4_front) is resumed through the window path (run r4_resume), against the
ids of the same decisions made in the window path from the start (run
r1_window, request 4; checked against the logged lineage by check_ids.py).
Read-only.  Usage: cmp_resume_ids.py <scratch root holding runs/>
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import protocol
S = Path(sys.argv[1])
truth = protocol.load_state(S / "runs" / "r1_window" / "mini_pnb106_a" / ".review_ui", 4)
d = S / "runs" / "r4_resume" / "mini_pnb106_a" / ".review_ui"
seq = [s for s in protocol.list_requests(d) if protocol.state_path(d, s).is_file()][0]
got = protocol.load_state(d, seq)
same_A = (truth["A"] != got["A"]).nnz == 0
print(f"same neuron set (A identical, K {truth['K']} vs {got['K']}): {same_A}")
t, g = truth["ids"], got["ids"]
wrong = int((t != g).sum())
print(f"ids after a MATLAB-started review is resumed in the window: {wrong} of {len(t)} columns carry a wrong id")
print("true ids  :", t.tolist())
print("shown ids :", g.tolist())
print("sim       :", np.round(got["sim"], 2).tolist())
new = int((g > 35).sum())
print(f"columns shown as 'new, not traceable' (id > 35): {new}; true number of split-made columns: {int((t > 35).sum())}")
print(f"columns with sim < 0.60 (the window's 'reshaped' warning): {int((got['sim'] < 0.6).sum())}")
