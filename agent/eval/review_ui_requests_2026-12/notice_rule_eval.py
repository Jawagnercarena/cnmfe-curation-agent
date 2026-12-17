"""Which rule would have caught #135 (second real pass) without crying wolf?
Replays the recorded reviews, read-only, and lists what candidate rules flag at
every request that came with a neuron set.

    notice_rule_eval.py <agent dir> <session folder> [<session folder> ...]

Rule "taken over": a cell of the current set whose footprint matches a cell
deleted earlier in this review (as it was shown in the pass that deleted it) at
LIKE_MIN or more, and by `margin` more than it matches its OWN footprint as it
was shown in the last pass the reviewer went through.  The engine's 'sim' rule
(below 0.60) is listed next to it.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

sys.path.insert(0, sys.argv[1])
from review_ui import protocol  # noqa: E402

LIKE_MIN = 0.60


def unit(A):
    A = sp.csc_matrix(A)
    n = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel()) + 1e-12
    return A @ sp.diags(1.0 / n)


for sdir in sys.argv[2:]:
    sess = Path(sdir)
    ui = sess / ".review_ui"
    seqs = protocol.list_requests(ui)
    reqs = {s: protocol.read_request(ui, s) for s in seqs}
    N = int(next(r for r in reqs.values() if r["kind"] == "pass")["n_review"])
    num, n_cand, _ = protocol.candidate_numbers(sess, N)
    num = np.asarray(num)

    def name(i):
        return f"#{int(num[i - 1])}" if i <= N else f"new{i}"

    print(f"\n=== {sess.name}: {len(seqs)} requests")
    last_pass = None
    for s in seqs:
        r = reqs[s]
        if not protocol.state_path(ui, s).is_file():
            continue
        st = protocol.load_state(ui, s)
        ids = [int(i) for i in st["ids"]]
        gone = [g for g in protocol.deleted_before(ui, s) if g["id"] not in ids]
        line = f"{s:3d} {r['kind']:5s} {str(r.get('view') or r.get('key') or ''):12s} K {st['K']:3d}  sim<0.60: " \
               f"{[name(i) for i, v in zip(ids, st['sim']) if v < 0.60]}"
        if last_pass is not None and gone:
            pst = protocol.load_state(ui, last_pass)
            pids = [int(i) for i in pst["ids"]]
            A, P = unit(st["A"]), unit(pst["A"])
            G = unit(sp.hstack([g["A"] for g in gone]).tocsc())
            D = np.asarray((A.T @ G).todense())                 # K x n_gone
            out = {}
            for margin in (0.0, 0.05, 0.10, 0.15):
                hits = []
                for k, ident in enumerate(ids):
                    if ident not in pids:
                        continue
                    own = float((A[:, k].T @ P[:, pids.index(ident)]).toarray().ravel()[0])
                    j = int(D[k].argmax())
                    if D[k, j] >= LIKE_MIN and D[k, j] - own >= margin:
                        hits.append(f"{name(ident)}~{name(gone[j]['id'])} del {D[k, j]:.2f} own {own:.2f}")
                out[margin] = hits
            line += f"\n      taken over (own = as in pass {last_pass}): margin 0: {len(out[0.0])}, 0.05: {len(out[0.05])}, " \
                    f"0.10: {len(out[0.10])}, 0.15: {len(out[0.15])}"
            for h in out[0.0]:
                line += "\n         " + h
        print(line)
        if r["kind"] == "pass" and protocol.rep_path(ui, s).is_file():
            last_pass = s
