"""Second real pass: is a saved neuron, by footprint and trace, a cell the
reviewer deleted rather than the cell he kept under that number?  Read-only.

    saved_vs_deleted.py <agent dir> <session folder>

For every saved neuron and every cell deleted during the review: the saved
footprint and trace against (a) the deleted cell and (b) the saved neuron's own
footprint and trace, both as they were on screen in the pass that deleted the
cell.  A case is listed when the saved neuron matches the deleted cell better
than itself on the footprint AND on the trace, with a footprint match of 0.60
or more.  'sim' is what the engine exported for the window's notice at the
Final Check after that pass (the notice fires below 0.60).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from review_ui import protocol  # noqa: E402

sess = Path(sys.argv[2])
ui = sess / ".review_ui"
N = int(protocol.read_request(ui, 1)["n_review"])
num, _n, _note = protocol.candidate_numbers(sess, N)
num = np.asarray(num)


def name(ident):
    return f"#{int(num[ident - 1])}" if ident <= N else f"new neuron {ident}"


def cos(a, b):
    return float(a.multiply(b).sum() / (np.sqrt(a.multiply(a).sum()) * np.sqrt(b.multiply(b).sum()) + 1e-12))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


seqs = protocol.list_requests(ui)
states = {s: protocol.load_state(ui, s) for s in seqs if protocol.state_path(ui, s).is_file()}
final_seq = max(s for s in seqs if protocol.read_request(ui, s).get("key") == "final_check")
fin = states[final_seq]
fin_ids = [int(i) for i in fin["ids"]]
gone = protocol.deleted_before(ui, final_seq + 1)
print(f"{len(fin_ids)} saved neurons; {len(gone)} cells deleted during the review")
cases = []
for k, ident in enumerate(fin_ids):
    a_f, c_f = fin["A"][:, k], fin["C_raw"][k]
    for g in gone:
        st = states[g["seq"]]
        ids = [int(i) for i in st["ids"]]
        if ident not in ids:
            continue                      # the saved neuron was not in that pass under this id
        j, jg = ids.index(ident), ids.index(g["id"])
        f_del, f_own = cos(a_f, st["A"][:, jg]), cos(a_f, st["A"][:, j])
        t_del, t_own = corr(c_f, st["C_raw"][jg]), corr(c_f, st["C_raw"][j])
        if f_del >= 0.60 and f_del > f_own and t_del > t_own:
            later = [s for s in states if s > g["seq"] and protocol.read_request(ui, s).get("key") == "final_check"]
            sim = None
            if later:
                st2 = states[min(later)]
                ids2 = [int(i) for i in st2["ids"]]
                if ident in ids2:
                    sim = float(st2["sim"][ids2.index(ident)])
            cases.append((f_del, ident, g, f_own, t_del, t_own, sim))
print(f"saved neurons that match a deleted cell better than themselves (footprint and trace): {len(cases)}")
for f_del, ident, g, f_own, t_del, t_own, sim in sorted(cases, key=lambda c: -c[0]):
    how = "motion-deleted" if g["motion"] else "deleted"
    print(f"  saved {name(ident)}: footprint {f_del:.2f} to {name(g['id'])} ({how} in request {g['seq']}) against "
          f"{f_own:.2f} to itself; trace r {t_del:.2f} against {t_own:.2f}; "
          + (f"sim at the next Final Check {sim:.2f}" if sim is not None else "no later Final Check"))
