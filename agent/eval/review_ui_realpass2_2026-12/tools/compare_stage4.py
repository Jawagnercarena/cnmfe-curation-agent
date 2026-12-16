"""Second real pass: the window review against the MATLAB review in progress,
candidate by candidate, at the point the MATLAB review had reached (stage 4,
after the video inspection).  Read-only on its inputs.

    compare_stage4.py <agent dir> <scratch root> <out dir>

Inputs  <root>/session/<name>/.review_ui/   the window run's record (exact ids)
        <root>/session/<name>/labels.mat    what the script's label rule wrote
        <root>/compare/matlab_halfway_export.mat   (tools/export_halfway.m)
Writes  <out dir>/per_candidate.tsv and prints the report.

How each side is known
  window  exactly: the engine numbers every neuron, and every reply names ids.
  MATLAB  by reconstruction.  The script keeps no ids.  Its neuron set is only
          ever re-ordered once (orderROIs('mean'), before the first pass, the
          same computation on the same file in both runs) and after that
          columns are only removed.  So a later set is an ordered subsequence
          of an earlier one, and is matched to it by the order-preserving
          alignment with the largest summed footprint similarity (the method
          of AcornReviewUI.match_in_order), not by "most similar footprint".
          What is NOT known for the MATLAB run: whether a candidate that is
          gone was deleted by the reviewer or removed by an update, and which
          cell a merged-away candidate went into.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

agent, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(agent))
from review_ui import protocol  # noqa: E402

sess = next(p for p in (root / "session").iterdir() if p.is_dir())
ui = sess / ".review_ui"
out.mkdir(parents=True, exist_ok=True)


def cosmat(A, B):
    A, B = sp.csc_matrix(A), sp.csc_matrix(B)
    na = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel()) + 1e-12
    nb = np.sqrt(np.asarray(B.multiply(B).sum(axis=0)).ravel()) + 1e-12
    return np.asarray((A.T @ B).todense()) / na[:, None] / nb[None, :]


def align_in_order(S):
    """S[i, j]: similarity of earlier column i and later column j, both in set
    order.  Every later column gets one earlier column, in increasing order,
    with the largest summed similarity.  Returns the earlier index per later
    column."""
    Kr, K = S.shape
    assert K <= Kr, (K, Kr)
    NEG = -1e15
    F = np.full((Kr + 1, K + 1), NEG)
    F[:, 0] = 0.0
    B = np.zeros((Kr + 1, K + 1), np.uint8)
    for i in range(1, Kr + 1):
        take = F[i - 1, :-1] + S[i - 1]
        skip = F[i - 1, 1:]
        better = take >= skip
        F[i, 1:] = np.where(better, take, skip)
        B[i, 1:] = np.where(better, 3, 1)
    assert F[Kr, K] > NEG / 2
    anc = np.full(K, -1)
    i, j = Kr, K
    while i > 0 and j > 0:
        if B[i, j] == 3:
            anc[j - 1] = i - 1
            i -= 1
            j -= 1
        else:
            i -= 1
    assert (anc >= 0).all() and (np.diff(anc) > 0).all()
    return anc


# ------------------------------------------------------------------ the window run
N = 177
num, n_cand, _note = protocol.candidate_numbers(sess, N)
num = np.asarray(num)
reqs = {s: protocol.read_request(ui, s) for s in protocol.list_requests(ui)}
reps = {s: sio.loadmat(str(protocol.rep_path(ui, s))) for s in reqs if protocol.rep_path(ui, s).is_file()}


def ints(v):
    return [int(i) for i in np.asarray(v).ravel()]


order1 = ints(protocol.load_state(ui, 1)["ids"])          # viewing order of the first pass
assert sorted(order1) == list(range(1, N + 1))
stage4_ids = set(ints(sio.loadmat(str(ui / "ids_stage_4.mat"))["ids"]))
final_seq = max(s for s, r in reqs.items() if r.get("key") == "final_check")
final_ids = ints(protocol.load_state(ui, final_seq)["ids"])

w_fate4 = {}            # candidate id -> fate at stage 4
w_final = {}            # candidate id -> fate at the end
owner = {}              # merged-away id -> survivor id
motion_w = set()
stage4_seq = None
events = []
for s in sorted(reqs):
    r = reqs[s]
    if r["kind"] == "ask" and r.get("key") == "manual_merge":
        stage4_seq = s                                    # the question right after stage 4
    if s not in reps:
        continue
    rep = reps[s]
    before4 = stage4_seq is None
    if r["kind"] == "pass":
        dele, mot = ints(rep["del_ids"]), set(ints(rep["motion_ids"]))
        motion_w |= mot
        for i in dele:
            what = f"deleted, {r['view']} pass {s}" + (" (motion)" if i in mot else "")
            if before4:
                w_fate4[i] = what
            w_final[i] = what
        events.append((s, f"{r['view']} pass", len(dele), len(mot),
                       len(ints(rep["split_ids"])) if "split_ids" in rep else 0))
    elif r["kind"] == "merge":
        groups = protocol.read_reply_groups(rep)
        for g in groups:
            for i in g[1:]:
                owner[i] = g[0]
                if before4:
                    w_fate4[i] = f"merged into #{int(num[g[0] - 1]) if g[0] <= N else g[0]}"
        events.append((s, "merge step", sum(len(g) - 1 for g in groups), 0, 0))


def root_of(i):
    while i in owner:
        i = owner[i]
    return i


for i in range(1, N + 1):
    if i in w_fate4:
        continue
    w_fate4[i] = "alive"
    assert i in stage4_ids, i
alive4_w = {i for i in range(1, N + 1) if w_fate4[i] == "alive"}
assert alive4_w == {i for i in stage4_ids if i <= N}
final_set = set(final_ids)
for i in range(1, N + 1):
    if i in final_set:
        w_final[i] = "alive (saved)"
    elif i in owner:
        r_ = root_of(i)
        tag = f"#{int(num[r_ - 1])}" if r_ <= N else f"new neuron {r_}"
        w_final[i] = (f"merged into {tag}, saved" if r_ in final_set
                      else f"merged into {tag}, which was deleted later")
    assert i in w_final, i

# ------------------------------------------------------------------ the MATLAB run
x = sio.loadmat(str(root / "compare" / "matlab_halfway_export.mat"))
A_rev, A_ck, A_bk = (sp.csc_matrix(x[k]) for k in ("A_review", "A_ck", "A_bk_1"))
ind_del = np.asarray(x["ind_del_1"]).ravel().astype(bool)
motion_fp = sp.csc_matrix(x["motion_fp"])
step = int(np.asarray(x["step"]).ravel()[0])
o = np.asarray(order1) - 1
S1 = cosmat(A_rev[:, o], A_bk)                 # candidates in viewing order x the set before the merge
anc_bk = align_in_order(S1)                    # per pre-merge column: position in the viewing order
id_bk = np.asarray(order1)[anc_bk]             # its candidate id
sim_bk = S1[anc_bk, np.arange(A_bk.shape[1])]
argmax_bk = np.asarray(order1)[S1.argmax(axis=0)]
post = np.flatnonzero(~ind_del)                # columns left after the merge step
S2 = cosmat(A_bk[:, post], A_ck)
anc_ck = align_in_order(S2)
id_ck = id_bk[post][anc_ck]
sim_ck = S2[anc_ck, np.arange(A_ck.shape[1])]

m_fate = {}
for i in range(1, N + 1):
    m_fate[i] = "gone before the merge (first pass, or the update after it)"
for c, i in enumerate(id_bk):
    m_fate[int(i)] = "merged away (pre-video merge)" if ind_del[c] else \
        "gone after the merge (video pass, or the update after the merge)"
for i in id_ck:
    m_fate[int(i)] = "alive"
# motion tags: each tagged footprint against the candidates (the script's own way)
Sm = cosmat(A_rev, motion_fp)
motion_m = {}
for j in range(motion_fp.shape[1]):
    b = int(Sm[:, j].argmax())
    motion_m[b + 1] = float(Sm[b, j])

# the script's label rule on the checkpoint, for comparison with the alignment
Sl = cosmat(A_rev, A_ck)
used = np.zeros(N, bool)
label_ck = np.zeros(N, int)
for jf in range(A_ck.shape[1]):
    col = Sl[:, jf].copy()
    col[used] = -np.inf
    bi = int(col.argmax())
    if col[bi] > 0.60:
        label_ck[bi] = 1
        used[bi] = True

# ------------------------------------------------------------------ report
KEPT_M = {"alive", "merged away (pre-video merge)"}


def kept_w(i):
    return w_fate4[i] == "alive" or w_fate4[i].startswith("merged into")


print(f"session {sess.name}: {N} review candidates ({n_cand} candidates, numbers as shown in the window)")
print("\nWINDOW RUN, in order")
for s, what, n1, n2, n3 in events:
    extra = f", {n2} as motion" if n2 else ""
    extra += f", {n3} split(s)" if n3 else ""
    print(f"  request {s:2d}  {what:15s} {n1:3d} " + ("merged away" if what == "merge step" else "deleted") + extra)
print(f"  stage 4 (after the video pass): {len(stage4_ids)} neurons = {len(alive4_w)} candidates + "
      f"{len([i for i in stage4_ids if i > N])} split-off parts; saved at the end: {len(final_ids)}")

print(f"\nMATLAB RUN (checkpoint of stage {step}), reconstructed")
print(f"  before the pre-video merge: {A_bk.shape[1]} neurons; merged away {int(ind_del.sum())}; at the checkpoint {A_ck.shape[1]}")
print(f"  alignment to the candidates: footprint similarity of the {A_bk.shape[1]} pairs  min {sim_bk.min():.2f}, "
      f"median {np.median(sim_bk):.2f}; below 0.60: {int((sim_bk < 0.60).sum())}")
print(f"  the same by 'most similar candidate': agrees for {int((argmax_bk == id_bk).sum())} of {A_bk.shape[1]}")
print(f"  checkpoint to the post-merge set: similarity of the {A_ck.shape[1]} pairs  min {sim_ck.min():.2f}, "
      f"median {np.median(sim_ck):.2f}; below 0.60: {int((sim_ck < 0.60).sum())}")
alive_m = {i for i in m_fate if m_fate[i] == "alive"}
lab = {i + 1 for i in np.flatnonzero(label_ck)}
print(f"  the script's label rule on the checkpoint would label {len(lab)} candidates keep; "
      f"{len(lab & alive_m)} of them are the aligned ones, {len(lab - alive_m)} are other candidates, "
      f"{len(alive_m - lab)} aligned ones get no label")
cnt = {}
for i in m_fate:
    cnt[m_fate[i]] = cnt.get(m_fate[i], 0) + 1
for k in sorted(cnt, key=lambda k: -cnt[k]):
    print(f"    {cnt[k]:3d}  {k}")
print("  motion tags: " + "; ".join(f"#{int(num[i - 1])} (match {v:.2f}, now: {m_fate[i].split(' (')[0]})"
                                    for i, v in sorted(motion_m.items())))

print("\nSTAGE 4, CANDIDATE BY CANDIDATE  (kept = alive, or merged into another cell)")
cells = {"kk": [], "kd": [], "dk": [], "dd": []}
for i in range(1, N + 1):
    cells[("k" if m_fate[i] in KEPT_M else "d") + ("k" if kept_w(i) else "d")].append(i)
print(f"  kept in both          {len(cells['kk']):3d}")
print(f"  deleted in both       {len(cells['dd']):3d}")
print(f"  MATLAB kept, window deleted   {len(cells['kd']):3d}   (of these deleted as motion in the window: "
      f"{sum(1 for i in cells['kd'] if '(motion)' in w_fate4[i])})")
print(f"  MATLAB deleted, window kept   {len(cells['dk']):3d}")
agree = len(cells["kk"]) + len(cells["dd"])
pm = (len(cells["kk"]) + len(cells["kd"])) / N
pw = (len(cells["kk"]) + len(cells["dk"])) / N
pe = pm * pw + (1 - pm) * (1 - pw)
print(f"  same decision for {agree} of {N} ({100 * agree / N:.0f}%); kept: MATLAB {len(cells['kk']) + len(cells['kd'])}, "
      f"window {len(cells['kk']) + len(cells['dk'])}; Cohen's kappa {(agree / N - pe) / (1 - pe):.2f}")


def nums(ids):
    return ", ".join(f"#{int(num[i - 1])}" for i in sorted(ids, key=lambda i: int(num[i - 1])))


print("\n  MATLAB kept, window deleted:\n    " + nums(cells["kd"]))
print("  MATLAB deleted, window kept:\n    " + nums(cells["dk"]))
mw = {i for i in motion_w if i <= N}
print(f"\n  motion deletes: window {len(mw)} candidates over the whole review "
      f"({sum(1 for i in mw if '(motion)' in w_fate4.get(i, ''))} before stage 4); MATLAB {len(motion_m)} tags")

print("\nWHAT THE WINDOW RUN DID AFTER STAGE 4 WITH THE CANDIDATES BOTH RUNS HAD KEPT")
later = {}
for i in cells["kk"]:
    f = w_final[i]
    key = ("saved" if f == "alive (saved)" else "merged into a saved cell" if f.endswith(", saved")
           else "merged into a cell deleted later" if "deleted later" in f else "deleted at 'Final Check'")
    later[key] = later.get(key, 0) + 1
for k in sorted(later, key=lambda k: -later[k]):
    print(f"    {later[k]:3d}  {k}")

print("\nTHE LABEL RULE AT THE END OF THE WINDOW RUN (labels.mat against the exact ids)")
lm = sio.loadmat(str(sess / "labels.mat"))
labels = np.asarray(lm["labels"]).ravel().astype(int)
motion_lab = np.asarray(lm["motion_delete"]).ravel().astype(int)
keep_lab = {i + 1 for i in np.flatnonzero(labels)}
saved_c = {i for i in final_ids if i <= N}
print(f"  saved neurons {len(final_ids)} ({len(saved_c)} carry a candidate's id); labelled keep {len(keep_lab)}")
print(f"  labelled keep and saved under that id: {len(keep_lab & saved_c)}")
wrong = sorted(keep_lab - saved_c, key=lambda i: int(num[i - 1]))
print(f"  labelled keep but NOT a saved id: {len(wrong)}" + (":" if wrong else ""))
for i in wrong:
    print(f"      #{int(num[i - 1])}: in the review it was -> {w_final[i]}")
missed = sorted(saved_c - keep_lab, key=lambda i: int(num[i - 1]))
print(f"  saved ids labelled delete: {len(missed)}" + (f": {nums(missed)}" if missed else ""))
print(f"  motion: labels.mat marks {int(motion_lab.sum())}; by id the review motion-deleted {len(mw)} candidates; "
      f"both: {len({i + 1 for i in np.flatnonzero(motion_lab)} & mw)}")

print("\nTHE PRE-VIDEO MERGE OF THE MATLAB RUN, AGAINST THE WINDOW RUN'S MERGES (whole review)")
# The merge log keeps which columns were merged away, not into which cell.  The
# cell is taken to be the checkpoint neuron whose footprint matches the
# merged-away footprint best; a low match means that cell is gone or unknown.
Sg = cosmat(A_bk[:, np.flatnonzero(ind_del)], A_ck)
same = 0
for row, c in enumerate(np.flatnonzero(ind_del)):
    mid = int(id_bk[c])
    k = int(Sg[row].argmax())
    sid, match = int(id_ck[k]), float(Sg[row, k])
    in_w = root_of(mid) == root_of(sid)
    same += in_w and match >= 0.30
    print(f"    #{int(num[mid - 1])} most likely into #{int(num[sid - 1])} (footprint match {match:.2f}"
          + ("" if match >= 0.30 else ", too low to say") + f"); in the window: "
          + ("the same two were merged" if in_w else
             f"not merged with each other (#{int(num[mid - 1])}: {w_final[mid]}; "
             f"#{int(num[sid - 1])}: {w_final[sid]})"))
print(f"  {same} of {int(ind_del.sum())} MATLAB merges were made in the window as well")
n_groups_w = len({root_of(i) for i in owner})
print(f"  the window run made {n_groups_w} merged cells out of {len(owner) + n_groups_w} neurons over the whole "
      f"review; the MATLAB run had not reached its second merge step")

rows = ["id\tnumber\tmatlab_stage4\tmatlab_motion_tag\twindow_stage4\twindow_final\tlabel_keep\tlabel_motion"]
for i in range(1, N + 1):
    rows.append("\t".join([str(i), str(int(num[i - 1])), m_fate[i], "1" if i in motion_m else "0",
                           w_fate4[i], w_final[i], str(labels[i - 1]), str(motion_lab[i - 1])]))
(out / "per_candidate.tsv").write_text("\n".join(rows) + "\n", encoding="ascii")
print(f"\nper-candidate table: {out / 'per_candidate.tsv'} ({N} rows)")
