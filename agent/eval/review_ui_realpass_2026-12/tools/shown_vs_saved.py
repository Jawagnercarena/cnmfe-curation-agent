"""Compare what the review window was last shown with what was saved.

Usage: shown_vs_saved.py <scratch session folder> <out_txt>

Read-only on the session folder; the output file must not exist.  The window
draws the neuron set MATLAB exports with each request (state_NNNN.mat: A, C,
C_raw, S).  The saved outputs are written from the same MATLAB object after
whatever updates ran since.  This takes the last state the window was sent
and the saved files (spatial_footprints.mat, C_raw.txt, C.txt, S.txt), pairs
the neurons by engine id, and prints per neuron how alike they are: cosine of
the footprints and Pearson correlation of each trace.  1.000 everywhere would
mean the reviewer saw exactly what was saved; lower values are what the
updates after the last pass changed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def main(argv) -> int:
    if len(argv) != 2:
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

    states = sorted(p for p in ui.glob("state_*.mat"))
    last = states[-1]
    seq = int(last.stem.split("_")[1])
    rq = json.loads((ui / f"req_{seq:04d}.json").read_text(encoding="utf-8", errors="replace"))
    s = sio.loadmat(str(last))
    ids = np.asarray(s["ids"]).ravel().astype(int).tolist()
    A = sp.csc_matrix(s["A"]).astype(np.float64)
    shown = {k: np.asarray(s[k], dtype=np.float64) for k in ("C", "C_raw", "S")}
    n_review = int(rq.get("n_review", len(ids)))
    number_of_id, n_cand, _note = candidate_numbers(sess, n_review)

    def num(i):
        return int(number_of_id[i - 1]) if i <= n_review else n_cand + (i - n_review)

    stages = sorted(ui.glob("ids_stage_*.mat"), key=lambda p: int(p.stem.split("_")[2]))
    final_ids = np.asarray(sio.loadmat(str(stages[-1]))["ids"]).ravel().astype(int).tolist()
    sf = np.asarray(sio.loadmat(str(sess / "spatial_footprints.mat"))["spatial_footprints"],
                    dtype=np.float64)
    saved = {k: np.loadtxt(str(sess / f"{k}.txt"), dtype=np.float64, ndmin=2)
             for k in ("C", "C_raw", "S")}
    say(f"session folder: {sess}")
    say(f"last state sent to the window: {last.name} (request {seq}, {rq['kind']} "
        f"{rq.get('view', '')}, {len(ids)} neurons, {shown['C'].shape[1]} frames)")
    say(f"saved: {sf.shape[0]} neurons, {saved['C'].shape[1]} frames; ids from {stages[-1].name}")
    say(f"saved ids not in that state: {[i for i in final_ids if i not in ids]}; "
        f"shown ids not saved: {[f'{i} (#{num(i)})' for i in ids if i not in final_ids]}")
    say("")
    say("column  neuron            footprint   C_raw      C          S       C_raw scale")
    say("                          cosine      r          r          r       (saved / shown, by std)")
    worst = {"fp": 1.0, "C_raw": 1.0, "C": 1.0}
    for j, i in enumerate(final_ids):
        if i not in ids:
            say(f"{j + 1:6d}  id {i} (#{num(i)}): not in the last state shown")
            continue
        k = ids.index(i)
        a = np.asarray(A[:, k].todense()).ravel()
        b = sf[j].ravel(order="F")
        cos = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        r_raw = corr(shown["C_raw"][k], saved["C_raw"][j])
        r_c = corr(shown["C"][k], saved["C"][j])
        r_s = corr(shown["S"][k], saved["S"][j])
        sd = shown["C_raw"][k].std()
        scale = saved["C_raw"][j].std() / sd if sd > 0 else float("nan")
        worst["fp"] = min(worst["fp"], cos)
        worst["C_raw"] = min(worst["C_raw"], r_raw)
        worst["C"] = min(worst["C"], r_c)
        say(f"{j + 1:6d}  {'id %d (#%d)' % (i, num(i)):<16s}  {cos:6.3f}     {r_raw:6.3f}     "
            f"{r_c:6.3f}     {r_s:6.3f}    {scale:6.3f}")
    say("")
    say(f"lowest footprint cosine {worst['fp']:.3f}; lowest C_raw r {worst['C_raw']:.3f}; "
        f"lowest C r {worst['C']:.3f}")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
