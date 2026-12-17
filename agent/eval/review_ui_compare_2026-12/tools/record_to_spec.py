"""From the record of a window review to a spec for the MATLAB test doubles.

Usage: record_to_spec.py <record .review_ui folder> <out spec.json>

Read-only on the record.  The output file must not exist and must not lie
inside the record's session folder.

The record: req_NNNN.json, rep_NNNN.mat and, for every pass and merge step,
state_NNNN.mat (protocol.py).  Only the requests of the engine that wrote
request 1 are used (same token), up to its 'done' request; a later engine's
requests (a probe after the review) are ignored and listed.

A reply names neurons by engine id.  The position of an id in that request's
`ids` is the column the MATLAB viewer shows it at, so every id becomes a
position here.

The spec (one JSON file, read by all four doubles):
  answers   [[title, answer], ...]             the questdlg double, as it was
  passes    one per viewer pass, in order:
              seq, view ("footprint" = viewNeurons, "video" = viewNeuronsVideo),
              n      the set size the viewer must be handed
              steps  what the reviewer types, call by call of input('', 's'):
                     {m, cmd, mask}: the viewer must be at position m; cmd is
                     's' (split; mask = which outline of `masks`), then for
                     every neuron its decision 'k' / 'd' / 'm'
              masks  [{px: [...]}, ...] the outlines in the order drawn, each
                     as 1-based MATLAB linear pixel indices into d1 x d2
  merges_m  one per merge step: seq, n (set size), groups [{pos: [...]}, ...]
            with the survivor first
  final     n_final, n_keep, n_motion of the record's closing request

Refused, because nothing in the record this job replays needs them and they
would be untested: a trim, and splits drawn in another order than the viewer
shows the neurons (the viewer order decides the column order of the new
neurons).
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

AGENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AGENT))
from review_ui import orient, protocol  # noqa: E402


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    ui = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    if not ui.is_dir():
        print(f"NOT A FOLDER: {ui}")
        return 2
    if out.exists() or ui.parent in out.parents:
        print(f"REFUSED: {out} exists already or lies inside the record's session folder")
        return 2

    seqs = protocol.list_requests(ui)
    reqs = {s: json.loads(protocol.req_path(ui, s).read_text(encoding="utf-8", errors="replace"))
            for s in seqs}
    if 1 not in reqs:
        print("no request 1 in the record")
        return 2
    token = reqs[1].get("token")
    answers, passes, merges, final = [], [], [], None
    ignored = []
    d1 = d2 = None
    for s in seqs:
        rq = reqs[s]
        if rq.get("token") != token or final is not None:
            ignored.append(s)
            continue
        kind = rq["kind"]
        if kind == "done":
            final = {"seq": s, "n_final": int(rq["n_final"]), "n_keep": int(rq["n_keep"]),
                     "n_motion": int(rq["n_motion"])}
            continue
        rep_file = protocol.rep_path(ui, s)
        if not rep_file.is_file():
            print(f"request {s} ({kind}) has no reply: the record is not a finished review")
            return 1
        rep = sio.loadmat(str(rep_file))
        if int(np.asarray(rep["abort"]).ravel()[0]) != 0 or int(np.asarray(rep["seq"]).ravel()[0]) != s:
            print(f"reply {s}: abort set, or it answers another request")
            return 1
        if kind == "ask":
            choice = str(np.asarray(rep["choice"]).ravel()[0])
            if choice not in rq["buttons"]:
                print(f"reply {s}: '{choice}' is not a button of '{rq['title']}'")
                return 1
            answers.append([rq["title"], choice])
            continue
        st = sio.loadmat(str(protocol.state_path(ui, s)), variable_names=["ids", "d1", "d2"])
        ids = np.asarray(st["ids"]).ravel().astype(int).tolist()
        d1, d2 = int(st["d1"].ravel()[0]), int(st["d2"].ravel()[0])
        n = int(rq["n"])
        if len(ids) != n or len(set(ids)) != n:
            print(f"request {s}: {len(ids)} ids in the state file, the request says n = {n}")
            return 1
        pos = {i: k + 1 for k, i in enumerate(ids)}
        if kind == "pass":
            dele = set(np.asarray(rep.get("del_ids", [])).ravel().astype(int).tolist())
            motion = set(np.asarray(rep.get("motion_ids", [])).ravel().astype(int).tolist())
            if not motion <= dele or not dele <= set(ids):
                print(f"reply {s}: motion ids outside the deletes, or a delete outside the set")
                return 1
            if int(np.asarray(rep["n_seen"]).ravel()[0]) != n:
                print(f"reply {s}: n_seen differs from the request's n")
                return 1
            splits, trims = protocol.read_reply_edits(rep, d1, d2)
            if trims:
                print(f"reply {s} holds {len(trims)} trim(s): not supported by these doubles")
                return 1
            masks = []
            split_pos = []
            px_raw = sp.csc_matrix(rep["split_px"]) if splits else None
            for j, (ident, mask) in enumerate(splits):
                px = orient.mask_to_matlab_index(mask)
                px = np.sort(np.asarray(px).ravel().astype(int))
                direct = np.sort(px_raw[:, j].indices.astype(int) + 1)
                if not np.array_equal(px, direct):
                    print(f"reply {s}, split {j + 1}: the mask read through protocol.read_reply_edits "
                          f"and the pixel column of the file disagree")
                    return 1
                if px.size == 0 or px.min() < 1 or px.max() > d1 * d2:
                    print(f"reply {s}, split {j + 1}: empty outline or pixels outside the frame")
                    return 1
                masks.append({"px": px.tolist()})
                split_pos.append(pos[ident])
            if any(split_pos[i] > split_pos[i + 1] for i in range(len(split_pos) - 1)):
                print(f"reply {s}: splits were drawn at positions {split_pos}, not in viewer "
                      f"order: not supported by these doubles")
                return 1
            steps = []
            for m in range(1, n + 1):
                ident = ids[m - 1]
                for j, p in enumerate(split_pos):
                    if p == m:
                        steps.append({"m": m, "cmd": "s", "mask": j + 1})
                cmd = "m" if ident in motion else ("d" if ident in dele else "k")
                steps.append({"m": m, "cmd": cmd, "mask": 0})
            passes.append({"seq": s, "view": rq["view"], "n": n, "steps": steps, "masks": masks,
                           "n_del": len(dele), "n_motion": len(motion), "n_split": len(masks),
                           "split_pos": split_pos, "split_px": [len(k["px"]) for k in masks]})
        elif kind == "merge":
            groups = protocol.read_reply_groups(rep)
            flat = [i for g in groups for i in g]
            if len(set(flat)) != len(flat) or not set(flat) <= set(ids) or any(len(g) < 2 for g in groups):
                print(f"reply {s}: the merge groups do not fit the set")
                return 1
            merges.append({"seq": s, "n": n, "groups": [{"pos": [pos[i] for i in g]} for g in groups],
                           "n_groups": len(groups)})
    if final is None:
        print("the record has no 'done' request: not a finished review")
        return 1

    spec = {"source": str(ui), "token": token, "d1": d1, "d2": d2, "answers": answers,
            "passes": passes, "merges_m": merges, "final": final}
    text = json.dumps(spec, indent=None, separators=(",", ":"))
    text.encode("ascii")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="ascii", newline="\n") as fh:
        fh.write(text + "\n")

    print(f"record {ui}")
    print(f"requests used: {len(seqs) - len(ignored)} of {len(seqs)}; ignored (another engine, or "
          f"after 'done'): {ignored}")
    print(f"questions: {len(answers)}")
    for k, (title, answer) in enumerate(answers, 1):
        print(f"  {k:2d} '{title}' -> '{answer}'")
    for p in passes:
        print(f"pass, request {p['seq']} ({p['view']}): set size {p['n']}, {p['n_del']} delete(s), "
              f"{p['n_motion']} of them motion, {p['n_split']} split(s) at positions {p['split_pos']} "
              f"with {p['split_px']} pixels; {len(p['steps'])} answers to input()")
        print(f"     delete positions: {[st['m'] for st in p['steps'] if st['cmd'] == 'd']}")
        print(f"     motion positions: {[st['m'] for st in p['steps'] if st['cmd'] == 'm']}")
    for mg in merges:
        print(f"merge step, request {mg['seq']}: set size {mg['n']}, {mg['n_groups']} group(s): "
              f"{[g['pos'] for g in mg['groups']]}")
    print(f"closing request {final['seq']}: n_final {final['n_final']}, n_keep {final['n_keep']}, "
          f"n_motion {final['n_motion']}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
