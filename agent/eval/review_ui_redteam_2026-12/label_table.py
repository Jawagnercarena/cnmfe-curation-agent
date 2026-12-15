"""Red team 2026-12: what labels.mat says about the cells a reviewer split,
trimmed, merged, kept or deleted in one finished mini-session run.

The run has to come from an instrumented engine root (make_inst_root.py), so the
true lineage of every final neuron is known from the log (see check_ids.py) and
does not depend on any footprint matching.  The label rule itself is the
script's own, unchanged (CNMFe_final_save.m:672-725): a review candidate is
labelled keep when a final footprint matches it at cosine > 0.60, one to one,
final neurons claiming in column order.

Usage: label_table.py <run session folder (holds labels.mat and .review_ui)>
"""
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from review_ui import protocol  # noqa: E402

sd = Path(sys.argv[1])
d = sd / ".review_ui"
lines = []
for lg in sorted(d.glob("engine_*.log")):
    lines += lg.read_text(errors="replace").splitlines()


def vec(text):
    text = text.strip()
    return [] if text.startswith("zeros") else [int(v) for v in re.findall(r"-?\d+", text)]


ids, next_id, n_review = None, None, None
parent_of = {}                       # id of a split-made neuron -> id it was cut from
for ln in lines:
    m = re.match(r"\s*(\d+) neurons in the review set", ln)
    if m and ids is None:
        n_review = int(m.group(1))
        ids = list(range(1, n_review + 1))
        next_id = n_review + 1
    if ln.startswith("[order]"):
        ids = [ids[i - 1] for i in vec(ln[len("[order]"):])]
    m = re.match(r"\[delete\] K=(\d+) idx=(.*)", ln)
    if m:
        k, idx = int(m.group(1)), vec(m.group(2))
        while len(ids) < k:
            ids.append(next_id)
            next_id += 1
        ids = [v for j, v in enumerate(ids, 1) if j not in set(idx)]
final_ids = ids

# what the reviewer did, from the replies
split_ids, trim_ids, del_ids, motion_ids, merged_away, survivors = [], [], [], [], [], []
for seq in protocol.list_requests(d):
    rp = protocol.rep_path(d, seq)
    if not rp.is_file():
        continue
    rep = sio.loadmat(str(rp))
    req = protocol.read_request(d, seq)
    if req["kind"] == "pass":
        st = protocol.load_state(d, seq)
        del_ids += np.asarray(rep["del_ids"], np.int64).ravel().tolist()
        motion_ids += np.asarray(rep["motion_ids"], np.int64).ravel().tolist()
        if "split_ids" in rep:
            sp = np.asarray(rep["split_ids"], np.int64).ravel().tolist()
            split_ids += sp
            nxt = max(int(st["ids"].max()), max(parent_of, default=0), n_review) + 1
            for s in sp:
                parent_of[nxt] = s
                nxt += 1
        if "trim_ids" in rep:
            trim_ids += np.asarray(rep["trim_ids"], np.int64).ravel().tolist()
    elif req["kind"] == "merge":
        for g in protocol.read_reply_groups(rep):
            survivors.append(g[0])
            merged_away += g[1:]

lab = sio.loadmat(str(sd / "labels.mat"))
labels = np.asarray(lab["labels"]).ravel().astype(int)
motion = np.asarray(lab["motion_delete"]).ravel().astype(int)
final_set = set(final_ids)
print(f"{sd.name}: {n_review} review candidates, {len(final_ids)} final neurons, "
      f"{int(labels.sum())} labelled keep, {int(motion.sum())} labelled motion delete")
print(f"final neurons that are review candidates (id <= {n_review}): "
      f"{sum(i <= n_review for i in final_ids)}; made by a split: "
      f"{sum(i > n_review for i in final_ids)}")


def lab_of(i):
    return "keep" if labels[i - 1] == 1 else ("MOTION delete" if motion[i - 1] else "delete")


kept_lab_del = [i for i in final_ids if i <= n_review and labels[i - 1] == 0]
gone_lab_keep = [i for i in range(1, n_review + 1) if i not in final_set and labels[i - 1] == 1]
print(f"A. candidates still in the final set but labelled DELETE: {len(kept_lab_del)} "
      f"of {sum(i <= n_review for i in final_ids)}: {kept_lab_del}")
print(f"B. candidates NOT in the final set but labelled KEEP: {len(gone_lab_keep)}: {gone_lab_keep}")
print("C. edited cells:")
for i in sorted(set(split_ids)):
    kids = [c for c, p in parent_of.items() if p == i]
    print(f"   split parent  id {i:3d}: in final set {i in final_set}; label {lab_of(i)}; parts "
          + ", ".join(f"id {c} (in final set {c in final_set}; no candidate, no label)" for c in kids))
for i in sorted(set(trim_ids)):
    print(f"   trimmed       id {i:3d}: in final set {i in final_set}; label {lab_of(i)}")
for s, gone in zip(survivors, [merged_away]):
    pass
for i in survivors:
    if i <= n_review:
        print(f"   merge survivor id {i:3d}: in final set {i in final_set}; label {lab_of(i)}")
for i in merged_away:
    if i <= n_review:
        print(f"   merged away   id {i:3d}: in final set {i in final_set}; label {lab_of(i)}")
for i in sorted(set(motion_ids)):
    if i <= n_review:
        print(f"   motion delete id {i:3d}: label {lab_of(i)}"
              + ("   <- the motion tag did not reach labels.mat" if not motion[i - 1] else ""))
plain_del = [i for i in sorted(set(del_ids) - set(motion_ids)) if i <= n_review]
print(f"   plain deletes {plain_del}: labels {[lab_of(i) for i in plain_del]}")
