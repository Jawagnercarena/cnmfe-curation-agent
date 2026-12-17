"""Check the result of the real review pass and account for every label.

Usage: check_result.py <scratch session folder> <out_txt>

Read-only on the session folder.  The output file must not exist and must not
lie inside the session folder.  No MATLAB: the reply, id and state files of
<session>/.review_ui are -v7 .mat files that scipy reads.

What it prints
  1. the outputs the saved review must have (handoff step 5.2)
  2. requests against replies (step 5.4)
  3. the label accounting (step 5.3): counts, the keep matching of
     CNMFe_final_save.m done again here from the footprints (cosine > 0.60,
     greedy, one candidate per final neuron) and compared with labels.mat,
     the motion matching done again likewise, and for every split and every
     merge group what became of each neuron and which label each candidate
     ended with.
Numbers: "id" is the engine's id (1..n_review = position in the review set,
above that a neuron made by a split); "#" is the number the window showed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

THRESH = 0.60          # the script's label threshold (CNMFe_final_save.m, labels block)


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    sess = Path(argv[0]).resolve()
    out = Path(argv[1]).resolve()
    if not sess.is_dir():
        print(f"NOT A FOLDER: {sess}")
        return 2
    if out.exists() or sess in out.parents:
        print(f"REFUSED: {out} exists already or lies inside the session folder")
        return 2
    ui = sess / ".review_ui"
    lines = []

    def say(text=""):
        lines.append(text)
        print(text)

    name = sess.name
    say(f"session folder: {sess}")

    # ------------------------------------------------------------ 1. outputs
    say("")
    say("== 1. outputs of the saved review")
    need = ["labels.mat", "review_meta.txt", "neuron.mat", "A.txt", "C.txt", "C_raw.txt",
            "S.txt", "C_df.txt", "ROIs.jpg", "Coor.mat", "spatial_footprints.mat"]
    missing = [n for n in need if not (sess / n).is_file()]
    say(f"required files present: {len(need) - len(missing)} of {len(need)}"
        + (f"; MISSING {missing}" if missing else ""))
    ndir = sess / f"{name}_neurons"
    n_img = len([p for p in ndir.iterdir() if p.is_file()]) if ndir.is_dir() else -1
    say(f"per-neuron image folder {ndir.name}: "
        + (f"{n_img} file(s)" if n_img >= 0 else "MISSING"))
    say(f"review_checkpoint.mat present: {(sess / 'review_checkpoint.mat').exists()}")
    say(f"review_checkpoint.mat.tmp present: {(sess / 'review_checkpoint.mat.tmp').exists()}")

    lab = sio.loadmat(str(sess / "labels.mat"))
    labels = np.asarray(lab["labels"]).ravel().astype(int)
    motion = np.asarray(lab["motion_delete"]).ravel().astype(int)
    say(f"labels.mat: labels length {labels.size}, motion_delete length {motion.size}; "
        f"values in labels {sorted(set(labels.tolist()))}, in motion_delete "
        f"{sorted(set(motion.tolist()))}")

    meta = {}
    for ln in (sess / "review_meta.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            meta[k.strip()] = v.strip()
    # without the machine field: this log is kept as a record in a public repository
    say("review_meta.txt: " + "; ".join(f"{k}: {v}" for k, v in meta.items() if k != "machine"))
    n_review = int(meta.get("n_review", -1))
    n_keep = int(meta.get("n_keep", -1))
    n_final = int(meta.get("n_final", -1))

    def txt_shape(fname):
        rows = cols = 0
        with open(sess / fname, "r", encoding="ascii", errors="replace") as fh:
            for ln in fh:
                if rows == 0:
                    cols = len(ln.split())
                rows += 1
        return rows, cols

    for fname in ("C.txt", "C_raw.txt", "S.txt", "C_df.txt"):
        r, c = txt_shape(fname)
        say(f"{fname}: {r} rows x {c} columns"
            + ("" if r == n_final else f"   <-- rows differ from n_final {n_final}"))
    r, c = txt_shape("A.txt")
    say(f"A.txt: {r} rows x {c} columns" + ("" if c == n_final else "   <-- columns differ from n_final"))
    zero_rows = 0
    with open(sess / "C_df.txt", "r", encoding="ascii", errors="replace") as fh:
        for i, ln in enumerate(fh, 1):
            vals = np.array(ln.split(), dtype=np.float64)
            if not np.any(vals):
                zero_rows += 1
                say(f"C_df.txt: row {i} is all zero")
    say(f"C_df.txt: {zero_rows} all-zero row(s)")

    # ---------------------------------------------------- 2. requests, replies
    say("")
    say("== 2. requests and replies")
    reqs = {}
    for p in sorted(ui.glob("req_*.json")):
        reqs[int(p.stem.split("_")[1])] = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    reps = {}
    for p in sorted(ui.glob("rep_*.mat")):
        reps[int(p.stem.split("_")[1])] = sio.loadmat(str(p))
    tokens = sorted(set(str(r.get("token")) for r in reqs.values()))
    lock = json.loads((ui / "lock.json").read_text(encoding="utf-8", errors="replace"))
    say(f"requests {len(reqs)} (seq {min(reqs)}..{max(reqs)}), replies {len(reps)}; "
        f"one token in all requests: {len(tokens) == 1}; equal to the lock's: "
        f"{tokens == [str(lock.get('token'))]}")
    for seq, rq in reqs.items():
        kind = rq["kind"]
        what = kind + (" " + rq.get("view", "") if kind == "pass" else "") \
            + (" " + rq.get("key", "") if kind == "ask" else "")
        if kind == "done":
            say(f"  {seq:04d} {what}: n_final {rq.get('n_final')}, n_keep {rq.get('n_keep')}, "
                f"n_motion {rq.get('n_motion')} (the closing request, no reply expected); "
                f"reply file present: {seq in reps}")
            continue
        if seq not in reps:
            say(f"  {seq:04d} {what}: NO REPLY FILE")
            continue
        rp = reps[seq]
        ab = int(np.asarray(rp["abort"]).ravel()[0])
        if kind == "ask":
            extra = "answer '" + str(np.asarray(rp["choice"]).ravel()[0]) + "'"
        elif kind == "pass":
            extra = (f"n {rq.get('n')}, n_seen {int(np.asarray(rp['n_seen']).ravel()[0])}, "
                     f"deletes {np.asarray(rp.get('del_ids', [])).size}, motion "
                     f"{np.asarray(rp.get('motion_ids', [])).size}, splits "
                     f"{int(np.asarray(rp['n_split']).ravel()[0])}, trims "
                     f"{int(np.asarray(rp['n_trim']).ravel()[0])}")
        else:
            extra = (f"n {rq.get('n')}, groups {int(np.asarray(rp['n_groups']).ravel()[0])}, "
                     f"sizes {np.asarray(rp.get('group_len', [])).ravel().astype(int).tolist()}")
        say(f"  {seq:04d} {what}: reply present, abort {ab}; {extra}")
    missing_rep = [s for s, rq in reqs.items() if rq["kind"] != "done" and s not in reps]
    say(f"pass / merge / question requests without a reply: {len(missing_rep)} {missing_rep or ''}")

    # ------------------------------------------------- 3. the label accounting
    say("")
    say("== 3. label accounting")
    say(f"labels.mat: keep {int((labels == 1).sum())}, delete {int((labels == 0).sum())}, "
        f"of them motion delete {int(motion.sum())}; candidates {labels.size}")
    say(f"review_meta.txt: n_review {n_review}, n_keep {n_keep}, n_final {n_final}; "
        f"n_final - n_keep = {n_final - n_keep}")
    say(f"motion_delete set where labels is keep: {int(((motion == 1) & (labels == 1)).sum())}")

    # the numbers the window showed
    agent_dir = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(agent_dir))
    from review_ui.protocol import candidate_numbers
    number_of_id, n_cand, note = candidate_numbers(sess, labels.size)
    number_of_id = np.asarray(number_of_id).astype(int)
    say(f"window numbers: {n_cand} candidates in candidate_features.npz, {labels.size} in the "
        f"review set" + (f"; NOTE {note}" if note else ""))

    def num(i):
        i = int(i)
        return int(number_of_id[i - 1]) if i <= labels.size else n_cand + (i - labels.size)

    def tag(i):
        return f"id {int(i)} (#{num(i)})"

    def lab_of(i):
        i = int(i)
        if i > labels.size:
            return "no label (not a review candidate)"
        if labels[i - 1] == 1:
            return "KEEP"
        return "delete, motion" if motion[i - 1] == 1 else "delete"

    # cross-check of the numbers against the window's own journals
    seen = bad = 0
    for p in sorted(ui.glob("journal_*.jsonl")):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            pairs = []
            if "number" in e and "id" in e:
                pairs.append((e["id"], e["number"]))
            if "ids" in e and "numbers" in e:
                pairs += list(zip(e["ids"], e["numbers"]))
            for i, n in pairs:
                seen += 1
                if num(i) != int(n):
                    bad += 1
                    say(f"  NUMBER MISMATCH in {p.name}: id {i} journal #{n}, here #{num(i)}")
    say(f"journal entries checked against these numbers: {seen}, mismatches {bad}")

    # ---- what happened to every id, in the order the files were written
    files = [(p.stat().st_mtime_ns, "rep", int(p.stem.split("_")[1]), p) for p in ui.glob("rep_*.mat")]
    files += [(p.stat().st_mtime_ns, "stage", int(p.stem.split("_")[2]), p)
              for p in ui.glob("ids_stage_*.mat")]
    files.sort()
    alive = set(range(1, labels.size + 1))
    next_id = labels.size + 1
    fate = {}                       # id -> text of what removed it
    parent = {}                     # new id -> id it was split off
    splits = []                     # (seq, parent, new id, n px)
    groups = []                     # (seq, [ids])
    motion_tags = []                # (seq, id) in the order the engine collected them
    stage_ids = {}
    say("")
    say("-- steps in the order their files were written")
    for _t, kind, n, p in files:
        if kind == "stage":
            st = sio.loadmat(str(p))
            ids = np.asarray(st["ids"]).ravel().astype(int).tolist()
            sim = np.asarray(st["sim"]).ravel().astype(float)
            stage_ids[n] = ids
            gone = sorted(alive - set(ids))
            new = sorted(set(ids) - alive)
            for i in gone:
                fate[i] = f"gone in an update before checkpoint stage {n} (no reviewer action)"
            alive = set(ids)
            low = [(ids[k], sim[k]) for k in range(len(ids)) if sim[k] < THRESH]
            say(f"  checkpoint stage {n}: {len(ids)} neurons"
                + (f"; gone without a reviewer action: {', '.join(tag(i) for i in gone)}" if gone else "")
                + (f"; ids NOT expected here: {new}" if new else "")
                + (f"; next_id in file {int(np.asarray(st['next_id']).ravel()[0])}, here {next_id}"
                   if int(np.asarray(st["next_id"]).ravel()[0]) != next_id else ""))
            for i, s in low:
                say(f"      footprint similarity to its own ancestor below {THRESH}: {tag(i)} sim {s:.3f}")
            continue
        rq = reqs.get(n, {})
        rp = reps[n]
        if rq.get("kind") == "pass":
            dele = np.asarray(rp.get("del_ids", [])).ravel().astype(int).tolist()
            mot = np.asarray(rp.get("motion_ids", [])).ravel().astype(int).tolist()
            spl = np.asarray(rp.get("split_ids", [])).ravel().astype(int).tolist()
            px = rp.get("split_px")
            npx = []
            if px is not None and len(spl):
                m = px.item() if isinstance(px, np.ndarray) and px.dtype == object else px
                m = sp.csc_matrix(m)
                npx = [int(m[:, k].count_nonzero()) for k in range(m.shape[1])]
            for k, par in enumerate(spl):
                new = next_id
                next_id += 1
                parent[new] = par
                alive.add(new)
                splits.append((n, par, new, npx[k] if k < len(npx) else -1))
            for i in dele:
                fate[i] = f"deleted in the {rq.get('view')} pass {n}" + (" as motion" if i in mot else "")
                alive.discard(i)
            for i in mot:
                motion_tags.append((n, i))
            not_del = [i for i in mot if i not in dele]
            say(f"  pass {n} ({rq.get('view')}, {rq.get('n')} neurons): {len(dele)} delete(s), "
                f"{len(mot)} of them motion, {len(spl)} split(s)"
                + (f"; motion ids not among the deletes: {not_del}" if not_del else ""))
        elif rq.get("kind") == "merge":
            glen = np.asarray(rp.get("group_len", [])).ravel().astype(int).tolist()
            gids = np.asarray(rp.get("group_ids", [])).ravel().astype(int).tolist()
            pos = 0
            for g in glen:
                grp = gids[pos:pos + g]
                pos += g
                groups.append((n, grp))
                for i in grp[1:]:
                    fate[i] = f"merged into {tag(grp[0])} at merge step {n}"
                    alive.discard(i)
            say(f"  merge step {n} ({rq.get('n')} neurons): {len(glen)} group(s), "
                f"{sum(glen) - len(glen)} neuron(s) merged away")
        elif rq.get("kind") == "ask":
            say(f"  question {n} ({rq.get('key')}): '{np.asarray(rp['choice']).ravel()[0]}'")
    last_stage = max(stage_ids)
    final_ids = stage_ids[last_stage]
    say(f"neurons left by this account: {len(alive)}; in the last checkpoint (stage {last_stage}): "
        f"{len(final_ids)}; the same set: {alive == set(final_ids)}")

    # ---- the keep matching again, from the footprints
    say("")
    say("-- the keep matching done again here (cosine of footprints, > 0.60, greedy)")
    st1 = sio.loadmat(str(ui / "state_0001.mat"))
    A_rev = sp.csc_matrix(st1["A"]).astype(np.float64)
    ids1 = np.asarray(st1["ids"]).ravel().astype(int)
    sim1 = np.asarray(st1["sim"]).ravel().astype(float)
    # The first pass shows the review set in the script's display order; the
    # labels are in review-set order, which is the id.  Put the columns back.
    order = np.argsort(ids1, kind="stable")
    A_rev = A_rev[:, order]
    say(f"review footprints: state_0001.mat, {A_rev.shape[0]} pixels x {A_rev.shape[1]} neurons, "
        f"columns put in id order; its ids are exactly 1..{labels.size}: "
        f"{sorted(ids1.tolist()) == list(range(1, labels.size + 1))}; already in that order in "
        f"the file: {ids1.tolist() == list(range(1, labels.size + 1))}; lowest similarity of a "
        f"column to the footprint it was loaded as: {sim1.min():.12f}")
    src = "spatial_footprints.mat"
    try:
        sf = np.asarray(sio.loadmat(str(sess / "spatial_footprints.mat"))["spatial_footprints"],
                        dtype=np.float64)
        A_fin = np.stack([sf[k].ravel(order="F") for k in range(sf.shape[0])], axis=1)
    except Exception as exc:                     # a v7.3 file: fall back to the text file
        src = f"A.txt (spatial_footprints.mat not readable: {type(exc).__name__})"
        A_fin = np.loadtxt(str(sess / "A.txt"), dtype=np.float64, ndmin=2)
    say(f"final footprints: {src}, {A_fin.shape[0]} pixels x {A_fin.shape[1]} neurons")
    last = sio.loadmat(str(ui / f"ids_stage_{last_stage}.mat"))
    chk = float(np.asarray(last["a_checksum"]).ravel()[0])
    say(f"sum of the final footprints {A_fin.sum():.6f}; checksum stored with checkpoint stage "
        f"{last_stage}: {chk:.6f}; relative difference {abs(A_fin.sum() - chk) / max(1.0, abs(chk)):.2e} "
        f"(equal = the saved neurons are the set of the last checkpoint, in its order)")
    nr = np.sqrt(np.asarray(A_rev.multiply(A_rev).sum(axis=0)).ravel()) + 1e-12
    nf = np.sqrt((A_fin ** 2).sum(axis=0)) + 1e-12
    corr = (A_rev.T @ A_fin) / nr[:, None] / nf[None, :]      # n_review x n_final
    corr = np.asarray(corr)
    mine = np.zeros(labels.size, dtype=int)
    used = np.zeros(labels.size, dtype=bool)
    claim = []
    for jf in range(A_fin.shape[1]):
        col = corr[:, jf].copy()
        col[used] = -np.inf
        bi = int(np.argmax(col))
        if col[bi] > THRESH:
            mine[bi] = 1
            used[bi] = True
            claim.append((bi + 1, float(col[bi])))
        else:
            claim.append((0, float(col[bi])))
    say(f"keep labels by this recomputation: {int(mine.sum())}; identical to labels.mat: "
        f"{bool(np.array_equal(mine, labels))}"
        + ("" if np.array_equal(mine, labels) else
           f"; differ at candidates {(np.flatnonzero(mine != labels) + 1).tolist()}"))
    say("final neuron (column, in saved order) -> the candidate whose keep label it made")
    for jf, (cand, c) in enumerate(claim):
        fid = final_ids[jf] if jf < len(final_ids) else 0
        own = f"{corr[fid - 1, jf]:.3f}" if 0 < fid <= labels.size else "n/a"
        best_any = int(np.argmax(corr[:, jf])) + 1
        if cand:
            txt = f"candidate {tag(cand)} cosine {c:.3f}"
            if cand != fid:
                txt += "   <-- not the candidate its id points to"
        else:
            txt = f"NO candidate above {THRESH} (best still free: cosine {c:.3f}; best of all: " \
                  f"{tag(best_any)} cosine {corr[best_any - 1, jf]:.3f})"
        say(f"  {jf + 1:2d}  {tag(fid):<16s} cosine with its own candidate {own:>5s} -> {txt}")
    kept_ids = [i + 1 for i in np.flatnonzero(labels == 1)]
    not_final = [i for i in kept_ids if i not in final_ids]
    say(f"candidates labelled KEEP: {', '.join(tag(i) for i in kept_ids)}")
    say(f"of them, candidates whose own id is NOT in the final set: "
        + (", ".join(f"{tag(i)} [{fate.get(i, 'fate unknown')}]" for i in not_final) or "none"))
    fin_cands = [i for i in final_ids if i <= labels.size]
    not_kept = [i for i in fin_cands if labels[i - 1] == 0]
    say(f"final neurons whose id is a review candidate: {len(fin_cands)}; of them labelled delete: "
        + (", ".join(f"{tag(i)} ({lab_of(i)})" for i in not_kept) or "none"))

    # ---- the motion matching again
    say("")
    say("-- the motion matching done again here (footprint at the time of the tag)")
    state_cache = {}

    def state_col(seq, i):
        if seq not in state_cache:
            s = sio.loadmat(str(ui / f"state_{seq:04d}.mat"))
            state_cache[seq] = (sp.csc_matrix(s["A"]).astype(np.float64),
                                np.asarray(s["ids"]).ravel().astype(int).tolist())
        A, ids = state_cache[seq]
        return np.asarray(A[:, ids.index(i)].todense()).ravel()

    mine_m = np.zeros(labels.size, dtype=int)
    Ar = A_rev.toarray() / nr[None, :]
    rows = []
    for seq, i in motion_tags:
        fp = state_col(seq, i)
        c = Ar.T @ (fp / (np.sqrt((fp ** 2).sum()) + 1e-12))
        bm = int(np.argmax(c))
        hit = c[bm] > THRESH
        if hit:
            mine_m[bm] = 1
        rows.append((seq, i, bm + 1, float(c[bm]), hit))
    before = int(mine_m.sum())
    mine_m[labels == 1] = 0
    say(f"motion tags sent by the window: {len(motion_tags)}; distinct candidates matched above "
        f"{THRESH}: {before}; after removing those labelled keep: {int(mine_m.sum())}; identical "
        f"to motion_delete in labels.mat: {bool(np.array_equal(mine_m, motion))}")
    for seq, i, cand, c, hit in rows:
        odd = []
        if not hit:
            odd.append("below the threshold: no motion label")
        elif cand != i:
            odd.append("matched a candidate other than its own id")
        if hit and labels[cand - 1] == 1:
            odd.append("that candidate is labelled KEEP, so the motion flag was dropped")
        if odd or seq != 1:
            say(f"  pass {seq}: tag on {tag(i)} -> candidate {tag(cand)} cosine {c:.3f}"
                + ("   <-- " + "; ".join(odd) if odd else ""))
    dup = {}
    for seq, i, cand, c, hit in rows:
        if hit:
            dup.setdefault(cand, []).append(i)
    for cand, who in dup.items():
        if len(who) > 1:
            say(f"  candidate {tag(cand)} was matched by {len(who)} tags: ids {who}")
    say("  (tags of pass 1 that matched their own candidate are not listed one by one)")

    # ---- splits, trims, merge groups
    def story(i):
        i = int(i)
        if i in final_ids:
            return f"in the final set (column {final_ids.index(i) + 1})"
        return fate.get(i, "fate unknown")

    say("")
    say("-- splits")
    if not splits:
        say("  none")
    for seq, par, new, npx in splits:
        say(f"  pass {seq}: part of {tag(par)} ({npx} px) became {tag(new)}")
        say(f"      parent {tag(par)}: {story(par)}; label of the candidate: {lab_of(par)}")
        chain = new
        steps = []
        while True:
            steps.append(f"{tag(chain)}: {story(chain)}")
            f = fate.get(chain, "")
            if f.startswith("merged into id "):
                chain = int(f.split("merged into id ")[1].split(" ")[0])
            else:
                break
        say("      part " + " -> ".join(steps))
    n_trim = sum(int(np.asarray(rp["n_trim"]).ravel()[0]) for s, rp in reps.items()
                 if reqs.get(s, {}).get("kind") == "pass")
    say("")
    say(f"-- trims: {n_trim}")
    say("")
    say("-- merge groups (the first id is the survivor the reviewer picked first)")
    for seq, grp in groups:
        say(f"  merge step {seq}: " + " + ".join(tag(i) for i in grp))
        say(f"      survivor {tag(grp[0])}: {story(grp[0])}")
        for i in grp:
            say(f"      {tag(i)}: label {lab_of(i)}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
