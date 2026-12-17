"""Follow footprints through the states the engine sent to the review window.

Usage: footprint_trajectory.py <scratch session folder> <out_txt> [id ...]

Read-only on the session folder; the output file must not exist.  For every
state_NNNN.mat in <session>/.review_ui (the neuron set at one request) and for
the saved result (spatial_footprints.mat with the ids of the last checkpoint)
it prints, per engine id: the number of pixels above zero, the weighted centre
(x = column, y = row, 1-based, full frame) and the cosine with the review
candidate of the same id (the footprint first shown in pass 1).  Without ids:
every id of the saved result plus every id whose similarity to its ancestor
fell below 0.60 at a checkpoint.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    sess = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    if out.exists() or sess in out.parents:
        print(f"REFUSED: {out} exists already or lies inside the session folder")
        return 2
    ui = sess / ".review_ui"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    agent_dir = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(agent_dir))
    from review_ui.protocol import candidate_numbers

    states = []                       # (label, ids, csc A)
    for p in sorted(ui.glob("state_*.mat")):
        s = sio.loadmat(str(p))
        seq = int(p.stem.split("_")[1])
        rq = json.loads((ui / f"req_{seq:04d}.json").read_text(encoding="utf-8", errors="replace"))
        what = rq["kind"] + (" " + rq.get("view", "") if rq["kind"] == "pass" else "")
        states.append((f"request {seq} ({what}, {rq.get('n')})",
                       np.asarray(s["ids"]).ravel().astype(int).tolist(),
                       sp.csc_matrix(s["A"]).astype(np.float64),
                       int(np.asarray(s["d1"]).ravel()[0]), int(np.asarray(s["d2"]).ravel()[0])))
    d1, d2 = states[0][3], states[0][4]
    ids1 = states[0][1]
    n_review = len(ids1)
    number_of_id, n_cand, _note = candidate_numbers(sess, n_review)

    def num(i):
        return int(number_of_id[i - 1]) if i <= n_review else n_cand + (i - n_review)

    A1 = states[0][2]
    ref = {i: np.asarray(A1[:, k].todense()).ravel() for k, i in enumerate(ids1)}

    stages = sorted(ui.glob("ids_stage_*.mat"), key=lambda p: int(p.stem.split("_")[2]))
    last = sio.loadmat(str(stages[-1]))
    final_ids = np.asarray(last["ids"]).ravel().astype(int).tolist()
    sf = np.asarray(sio.loadmat(str(sess / "spatial_footprints.mat"))["spatial_footprints"],
                    dtype=np.float64)
    A_fin = sp.csc_matrix(np.stack([sf[k].ravel(order="F") for k in range(sf.shape[0])], axis=1))
    states.append((f"saved result ({len(final_ids)})", final_ids, A_fin, d1, d2))

    want = [int(a) for a in argv[2:]]
    if not want:
        want = list(final_ids)
        for p in stages:
            st = sio.loadmat(str(p))
            ids = np.asarray(st["ids"]).ravel().astype(int)
            sim = np.asarray(st["sim"]).ravel().astype(float)
            want += [int(i) for i in ids[sim < 0.60] if int(i) not in want]

    def describe(col):
        nz = np.flatnonzero(col > 0)
        if nz.size == 0:
            return 0, float("nan"), float("nan"), 0.0
        w = col[nz]
        rows = nz % d1
        cols = nz // d1
        return nz.size, float((cols * w).sum() / w.sum()) + 1, float((rows * w).sum() / w.sum()) + 1, float(w.sum())

    say(f"session folder: {sess}")
    say(f"frame {d1} x {d2}; review set {n_review}; x = column, y = row (1-based); cosine is with "
        f"the review candidate of the same id")
    for i in want:
        say("")
        say(f"id {i} (#{num(i)})" + ("" if i in ref else "   [made by a split: no review candidate of its own]"))
        prev = None
        for label, ids, A, _a, _b in states:
            if i not in ids:
                say(f"    {label:<34s} not in the set")
                prev = None
                continue
            col = np.asarray(A[:, ids.index(i)].todense()).ravel()
            n, x, y, w = describe(col)
            cos_own = ""
            if i in ref:
                r = ref[i]
                cos_own = f"{float(col @ r) / (np.linalg.norm(col) * np.linalg.norm(r) + 1e-12):6.3f}"
            cos_prev = ""
            if prev is not None:
                cos_prev = f"{float(col @ prev) / (np.linalg.norm(col) * np.linalg.norm(prev) + 1e-12):6.3f}"
            say(f"    {label:<34s} {n:5d} px  centre x {x:6.1f} y {y:6.1f}  sum {w:9.1f}  "
                f"cosine own candidate {cos_own or '   n/a'}  cosine previous state {cos_prev or '   n/a'}")
            prev = col
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
