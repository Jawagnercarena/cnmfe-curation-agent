"""How each saved neuron's trace changed from one update to the next.

Usage: trace_across_updates.py <scratch session folder> <out_txt>

Read-only on the session folder; the output file must not exist.  Uses the
states MATLAB sent to the review window (state_NNNN.mat: C_raw, C per neuron,
with engine ids) and the saved C_raw.txt / C.txt.  For every saved neuron and
every state it is in:
  pnr     peak of the denoised trace C over the noise of the raw trace C_raw
          (noise = 1.4826 * MAD of the frame-to-frame difference / sqrt(2));
          scale-free, so a change of footprint scaling does not move it
  r_prev  Pearson correlation of C_raw with the same neuron's C_raw in the
          state before
  r_first correlation of C_raw with its C_raw in the first state it appears in
A drop in pnr, or a low r, after an update is a trace the update made worse or
turned into a different signal.  This describes one session; it is not a rate.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio


def noise_sd(x):
    d = np.diff(x)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)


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

    states = []                               # (label, ids, C_raw, C)
    n_review = None
    for p in sorted(ui.glob("state_*.mat")):
        seq = int(p.stem.split("_")[1])
        rq = json.loads((ui / f"req_{seq:04d}.json").read_text(encoding="utf-8", errors="replace"))
        s = sio.loadmat(str(p), variable_names=["ids", "C_raw", "C"])
        ids = np.asarray(s["ids"]).ravel().astype(int).tolist()
        if n_review is None:
            n_review = len(ids)
        states.append((f"req {seq}", ids, np.asarray(s["C_raw"], np.float64),
                       np.asarray(s["C"], np.float64)))
    stages = sorted(ui.glob("ids_stage_*.mat"), key=lambda p: int(p.stem.split("_")[2]))
    final_ids = np.asarray(sio.loadmat(str(stages[-1]))["ids"]).ravel().astype(int).tolist()
    states.append(("saved", final_ids,
                   np.loadtxt(str(sess / "C_raw.txt"), dtype=np.float64, ndmin=2),
                   np.loadtxt(str(sess / "C.txt"), dtype=np.float64, ndmin=2)))
    number_of_id, n_cand, _note = candidate_numbers(sess, n_review)

    def num(i):
        return int(number_of_id[i - 1]) if i <= n_review else n_cand + (i - n_review)

    labels = [st[0] for st in states]
    say(f"session folder: {sess}")
    say("states: " + ", ".join(f"{st[0]} ({len(st[1])} neurons)" for st in states))
    say("an update ran between: req 1 and req 4 (intermediate), req 4 and req 5 (after the merge), "
        "req 8 and req 10 (final), req 10 and saved (after the last delete); none between req 5 and req 8")
    say("")
    head = "neuron".ljust(16) + "".join(f"{lab:>10s}" for lab in labels)
    table = {"pnr": [], "r_prev": [], "r_first": []}
    per = {}
    for i in final_ids:
        pnr, rp, rf = [], [], []
        prev = first = None
        for _lab, ids, Craw, C in states:
            if i not in ids:
                pnr.append(None), rp.append(None), rf.append(None)
                prev = None
                continue
            k = ids.index(i)
            x = Craw[k]
            sn = noise_sd(x)
            pnr.append(float(C[k].max() / sn) if sn > 0 else float("nan"))
            rp.append(corr(x, prev) if prev is not None else None)
            rf.append(corr(x, first) if first is not None else None)
            prev = x
            if first is None:
                first = x
        per[i] = (pnr, rp, rf)

    def row(i, vals, fmt):
        return f"id {i} (#{num(i)})".ljust(16) + "".join(
            f"{'-':>10s}" if v is None else f"{v:>10{fmt}}" for v in vals)

    for key, title, fmt in ((0, "pnr: peak of C over the noise of C_raw", ".1f"),
                            (1, "r_prev: C_raw against the state before", ".3f"),
                            (2, "r_first: C_raw against the first state", ".3f")):
        say(f"== {title}")
        say(head)
        for i in final_ids:
            say(row(i, per[i][key], fmt))
        say("")

    say("== change of pnr over each update, saved neurons present on both sides")
    steps = [(0, 1, "intermediate update (req 1 -> req 4)"),
             (1, 2, "merge + update (req 4 -> req 5)"),
             (3, 4, "final update (req 8 -> req 10)"),
             (4, 5, "update after the last delete (req 10 -> saved)"),
             (0, 5, "first state -> saved")]
    for a, b, title in steps:
        ratios = []
        for i in final_ids:
            pa, pb = per[i][0][a], per[i][0][b]
            if pa is not None and pb is not None and pa > 0:
                ratios.append((pb / pa, i))
        if not ratios:
            continue
        r = np.array([x[0] for x in ratios])
        down = sorted((x for x in ratios if x[0] < 0.8), key=lambda t: t[0])
        up = [x for x in ratios if x[0] > 1.25]
        say(f"{title}: n {len(r)}, median ratio {np.median(r):.2f}, lowest {r.min():.2f}, "
            f"highest {r.max():.2f}; fell by more than 20%: {len(down)}; rose by more than 25%: {len(up)}")
        for ratio, i in down:
            say(f"      fell: id {i} (#{num(i)}) to {ratio:.2f} of its pnr before")
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
