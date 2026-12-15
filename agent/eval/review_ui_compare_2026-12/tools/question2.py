"""Question 2: do deleted cells come back under the numbers of kept cells?

Usage: question2.py <label> <export of the run> <stage source> <W0 session folder> <out_txt>

  export         plain-array export of the run's saved result (export_run.m)
  stage source   where the run's sets of each stage are: a snapshot folder of
                 a MATLAB-path run (pass_seqNNNN.mat, merge_seqNNNN.mat,
                 merge_seqNNNN_after.mat) or the .review_ui folder of a
                 window-path run (state_NNNN.mat)
  W0 session     the folder with W0's record: the decisions (replies), the ids
                 of every stage and the states the cases are measured against

Read-only; the output file must not exist.

Part A, the cases.  For every saved column of the run: footprint cosine and
C_raw correlation with (1) the neuron of the same id in W0's state_0008.mat,
the last set before the final update, and (2) every neuron Julian deleted, as
it was in the W0 state of the pass he deleted it in; the best deleted match is
printed.  The four cases of the brief are printed first.  "Footprint" is the
cosine of two footprint columns, "trace" the Pearson correlation of two C_raw
rows, as in the brief.

Part B, a footprint's similarity to itself across each update, from the run's
own stage sets: the set just before the update against the set just after it,
neuron by neuron.  Columns are named by W0's ids of the same stage; that is
valid only when the run has W0's set size at every stage (checked here) and
the stage table shows the columns correspond.  The set before the
intermediate update is the pass-1 set with the recorded splits and deletes
applied here (a product with a 0 / 1 mask, exact).  The set before an update
that follows a merge step is the `_after` snapshot when the run has one; a
window-path run has none, and there the survivors of that step's merge groups
are left out.  W0's own values (ids_stage_N.mat) are printed beside them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[2]
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(HERE))
from compare_exports import load_export  # noqa: E402
from review_ui import protocol  # noqa: E402
from review_ui.protocol import candidate_numbers  # noqa: E402

CASES = [(16, 92, 5, 83), (8, 31, 1, 76), (7, 46, 10, 70), (18, 109, 5, 26)]
# (saved column, its id, the W0 pass state in which a deleted neuron is taken, that neuron's id)


def unit(v):
    n = np.sqrt((v * v).sum())
    return v / n if n > 0 else v


def cos(u, v) -> float:
    nu, nv = np.sqrt((u * u).sum()), np.sqrt((v * v).sum())
    return float((u * v).sum() / (nu * nv)) if nu > 0 and nv > 0 else float("nan")


def pear(x, y) -> float:
    x = np.asarray(x, np.float64) - np.mean(x)
    y = np.asarray(y, np.float64) - np.mean(y)
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def load_state(path) -> dict:
    m = sio.loadmat(str(path))
    A = sp.csc_matrix(m["A"]).astype(np.float64)
    K = A.shape[1]
    C_raw = np.asarray(m["C_raw"]).reshape(K, -1) if np.asarray(m["C_raw"]).shape[0] != K \
        else np.asarray(m["C_raw"])
    ids = np.asarray(m["ids"]).ravel().astype(int).tolist() if "ids" in m else None
    return {"A": A, "C_raw": C_raw, "ids": ids, "K": K}


def stage_file(src: Path, seq: int, after: bool = False):
    """The file that holds the run's set at request <seq> (None when absent)."""
    names = [f"merge_seq{seq:04d}_after.mat"] if after else \
        [f"state_{seq:04d}.mat", f"pass_seq{seq:04d}.mat", f"merge_seq{seq:04d}.mat"]
    for n in names:
        if (src / n).is_file():
            return src / n
    return None


def main(argv) -> int:
    if len(argv) != 5:
        print(__doc__)
        return 2
    label = argv[0]
    exp_path, src, w0, out = (Path(a).resolve() for a in argv[1:])
    if out.exists():
        print(f"REFUSED: {out} exists already")
        return 2
    ui = w0 / ".review_ui"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    ex = load_export(exp_path)
    K = ex["K"]
    say(f"=== question 2, run {label} ===")
    say(f"saved result: {exp_path} ({K} neurons)")
    say(f"stage sets:   {src}")
    say(f"measured against W0's record: {ui}")

    # ---- W0's record: requests, replies, states, ids
    reqs = {}
    token = None
    for s in protocol.list_requests(ui):
        rq = json.loads(protocol.req_path(ui, s).read_text(encoding="utf-8", errors="replace"))
        token = token or rq.get("token")
        if rq.get("token") == token:
            reqs[s] = rq
    w0_state = {s: load_state(protocol.state_path(ui, s)) for s, rq in reqs.items()
                if rq["kind"] in ("pass", "merge")}
    reps = {s: sio.loadmat(str(protocol.rep_path(ui, s))) for s, rq in reqs.items()
            if rq["kind"] in ("pass", "merge")}
    stage = {}
    for p in sorted(ui.glob("ids_stage_*.mat")):
        m = sio.loadmat(str(p))
        stage[int(p.stem.split("_")[2])] = {
            "ids": np.asarray(m["ids"]).ravel().astype(int).tolist(),
            "sim": np.asarray(m["sim"]).ravel().astype(float).tolist()}
    final_ids = stage[7]["ids"]
    n_review = int(reqs[1]["n_review"])
    number_of_id, n_cand, _ = candidate_numbers(w0, n_review)
    number_of_id = np.asarray(number_of_id).astype(int)

    def num(i):
        i = int(i)
        return int(number_of_id[i - 1]) if i <= n_review else n_cand + (i - n_review)

    def tag(i):
        return f"#{num(i)} (id {int(i)})"

    def w0_col(seq, ident):
        st = w0_state[seq]
        k = st["ids"].index(ident)
        return np.asarray(st["A"][:, k].todense()).ravel(), np.asarray(st["C_raw"][k], np.float64)

    def saved_col(j):
        return np.asarray(ex["A"][:, j].todense()).ravel(), ex["C_raw"][j]

    # every neuron Julian deleted, as it was in the pass he deleted it in
    deleted = []
    for s in sorted(reps):
        if reqs[s]["kind"] != "pass":
            continue
        dele = np.asarray(reps[s].get("del_ids", [])).ravel().astype(int).tolist()
        mot = set(np.asarray(reps[s].get("motion_ids", [])).ravel().astype(int).tolist())
        for i in dele:
            deleted.append((s, i, i in mot))
    say(f"neurons deleted by the reviewer in W0: {len(deleted)} "
        f"({sum(1 for d in deleted if d[2])} of them as motion), over passes "
        f"{sorted(set(d[0] for d in deleted))}")

    # ------------------------------------------------------------- part A
    say("")
    say("== A. the saved neurons against W0's states")
    if K != len(final_ids):
        say(f"the run saved {K} neurons, W0 saved {len(final_ids)}: columns cannot be named by "
            f"W0's ids; part A is not printed")
    else:
        say("the four cases of the brief (saved column | with itself in state_0008 | with the "
            "deleted neuron):")
        for colno, ident, dseq, did in CASES:
            fa, ca = saved_col(colno - 1)
            if final_ids[colno - 1] != ident:
                say(f"  column {colno}: W0's id there is {final_ids[colno - 1]}, not {ident}")
                continue
            f8, c8 = w0_col(8, ident)
            fd, cd = w0_col(dseq, did)
            say(f"  column {colno:2d}, {tag(ident):16s}: itself in state_0008: footprint "
                f"{cos(fa, f8):.3f}, trace {pear(ca, c8):.3f} | deleted {tag(did)} in "
                f"state_{dseq:04d}: footprint {cos(fa, fd):.3f}, trace {pear(ca, cd):.3f}; "
                f"saved pixels {int(np.count_nonzero(fa))}")
        say("")
        say("all saved columns: with itself in state_0008, and the deleted neuron it resembles "
            "most (footprint)")
        dA = np.stack([unit(w0_col(s, i)[0]) for s, i, _ in deleted], axis=1)
        for j in range(K):
            ident = final_ids[j]
            fa, ca = saved_col(j)
            if ident in w0_state[8]["ids"]:
                f8, c8 = w0_col(8, ident)
                own = f"footprint {cos(fa, f8):.3f}, trace {pear(ca, c8):.3f}"
            else:
                own = "not in state_0008"
            sims = unit(fa) @ dA
            k = int(np.argmax(sims))
            s, i, mo = deleted[k]
            _, cd = w0_col(s, i)
            say(f"  column {j + 1:2d}, {tag(ident):16s}: itself: {own} | most like deleted "
                f"{tag(i)} (pass {s}{', motion' if mo else ''}): footprint {sims[k]:.3f}, "
                f"trace {pear(ca, cd):.3f}")

    # ------------------------------------------------------------- part B
    say("")
    say("== B. similarity of a footprint to itself across each update, from this run's own sets")

    def run_set(seq, after=False):
        f = stage_file(src, seq, after)
        return (load_state(f), f.name) if f is not None else (None, None)

    def dense(A):
        return np.asarray(A.todense())

    def apply_pass(A, ids, seq, next_id):
        """The recorded splits and deletes of pass <seq> applied to the set
        (columns A, ids): viewNeurons' statements for 's' and the delete."""
        rep = reps[seq]
        st = sio.loadmat(str(protocol.state_path(ui, seq)), variable_names=["d1", "d2"])
        d1, d2 = int(st["d1"].ravel()[0]), int(st["d2"].ravel()[0])
        splits, trims = protocol.read_reply_edits(rep, d1, d2)
        A = A.copy()
        ids = list(ids)
        new_cols, new_ids = [], []
        for ident, mask in splits:
            mv = np.asarray(mask, bool).flatten(order="F").astype(np.float64)
            k = ids.index(ident)
            col = A[:, k].copy()
            new_cols.append(col * mv)
            A[:, k] = col * (1.0 - mv)
            new_ids.append(next_id)
            next_id += 1
        dele = set(np.asarray(rep.get("del_ids", [])).ravel().astype(int).tolist())
        keep = [k for k, i in enumerate(ids) if i not in dele]
        A2 = np.concatenate([A[:, keep]] + [c[:, None] for c in new_cols], axis=1) \
            if new_cols else A[:, keep]
        return A2, [ids[k] for k in keep] + new_ids, next_id

    def by_id_sims(A_before, ids_before, A_after, ids_after):
        out_ = {}
        for k, i in enumerate(ids_after):
            if i in ids_before:
                out_[i] = cos(A_before[:, ids_before.index(i)], A_after[:, k])
        return out_

    def report(name, sims, w0_stage, skipped=()):
        st = stage[w0_stage]
        w0_sim = dict(zip(st["ids"], st["sim"]))
        vals = [v for v in sims.values() if v == v]
        low = sorted((v, i) for i, v in sims.items() if v < 0.60)
        w0_low = sorted((v, i) for i, v in w0_sim.items() if v < 0.60)
        dev = [abs(sims[i] - w0_sim[i]) for i in sims if i in w0_sim]
        say(f"  {name}: {len(sims)} neurons compared"
            + (f" (left out, survivors of that step's merge groups: {len(skipped)})" if skipped else "")
            + f"; lowest {min(vals):.3f}; below 0.60: {len(low)}; largest difference from W0's "
              f"stored value over these neurons: {max(dev) if dev else float('nan'):.3g}")
        for v, i in low:
            say(f"      {tag(i)}: {v:.3f} (W0 stored {w0_sim.get(i, float('nan')):.3f})")
        for v, i in w0_low:
            if i not in dict((b, a) for a, b in low):
                say(f"      W0 had {tag(i)} at {v:.3f}; here "
                    f"{sims.get(i, float('nan')):.3f}")

    ok = True
    sets = {}
    for seq in sorted(w0_state):
        s, fname = run_set(seq)
        if s is None:
            say(f"  no set of request {seq} in {src}")
            ok = False
            continue
        sets[seq] = s
        if s["K"] != w0_state[seq]["K"]:
            say(f"  request {seq}: this run has {s['K']} neurons, W0 {w0_state[seq]['K']}: "
                f"W0's ids cannot name the columns")
            ok = False
    if ok and K == len(final_ids):
        pass_seqs = [s for s in sorted(reqs) if reqs[s]["kind"] == "pass"]
        merge_seqs = [s for s in sorted(reqs) if reqs[s]["kind"] == "merge"]
        p1, m1, p2, m2, p3 = pass_seqs[0], merge_seqs[0], pass_seqs[1], merge_seqs[1], pass_seqs[2]
        # intermediate update: after pass 1 -> merge step 1
        A0, ids0, nxt = apply_pass(dense(sets[p1]["A"]), w0_state[p1]["ids"], p1, n_review + 1)
        say(f"  set after pass {p1} as applied here: {A0.shape[1]} neurons; ids equal W0's "
            f"checkpoint stage 1: {ids0 == stage[1]['ids']}")
        report("intermediate update (W0 checkpoint stage 2)",
               by_id_sims(A0, ids0, dense(sets[m1]["A"]), w0_state[m1]["ids"]), 2)

        def after_merge(mseq):
            """(A, ids, skipped survivors) of the set after merge step mseq."""
            s_after, _ = run_set(mseq, after=True)
            groups = protocol.read_reply_groups(reps[mseq])
            gone = {i for g in groups for i in g[1:]}
            ids_after = [i for i in w0_state[mseq]["ids"] if i not in gone]
            if s_after is not None:
                return dense(s_after["A"]), ids_after, []
            surv = [g[0] for g in groups]
            A = dense(sets[mseq]["A"])
            keep = [k for k, i in enumerate(w0_state[mseq]["ids"]) if i not in gone and i not in surv]
            return A[:, keep], [w0_state[mseq]["ids"][k] for k in keep], surv

        A1, ids1, sk1 = after_merge(m1)
        report(f"update after merge step {m1} (W0 checkpoint stage 3)",
               by_id_sims(A1, ids1, dense(sets[p2]["A"]), w0_state[p2]["ids"]), 3, sk1)
        A2, ids2, sk2 = after_merge(m2)
        report("final update (W0 checkpoint stage 6)",
               by_id_sims(A2, ids2, dense(sets[p3]["A"]), w0_state[p3]["ids"]), 6, sk2)
        A3, ids3, _ = apply_pass(dense(sets[p3]["A"]), w0_state[p3]["ids"], p3, 10 ** 6)
        report("update after the final-check delete (W0 checkpoint stage 7)",
               by_id_sims(A3, ids3, dense(ex["A"]), final_ids), 7)
    else:
        say("  part B not computed: the run's set sizes are not W0's at every stage")

    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
