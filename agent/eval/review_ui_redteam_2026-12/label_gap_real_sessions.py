"""Red team 2026-12: how often does the existing label rule leave a FINAL (kept)
neuron without a keep label on real, finished sessions?

READ-ONLY on DATA_PARENT.  Uses only review_meta.txt, which CNMFe_final_save.m
writes next to labels.mat: n_final = neurons in the saved set, n_keep = review
candidates labelled keep (= final neurons that claimed a candidate at cosine
> 0.60).  n_final - n_keep is therefore the number of saved neurons whose
candidate is NOT labelled keep: a kept cell whose footprint moved below 0.60, a
neuron made by a split, or a kept cell whose candidate was claimed by another
neuron.  It cannot tell these apart, and it does not count the reverse error
(a deleted candidate labelled keep).

Usage: label_gap_real_sessions.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_config import DATA_PARENT

rows = []
skipped = {"no n_final/n_keep": 0, "unreadable": 0}
for area in sorted(p for p in DATA_PARENT.iterdir() if p.is_dir() and not p.name.startswith(".")):
    for task in sorted(p for p in area.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for sd in sorted(p for p in task.iterdir() if p.is_dir() and not p.name.startswith(".")):
            f = sd / "review_meta.txt"
            if not f.is_file():
                continue
            try:
                kv = dict(ln.split(": ", 1) for ln in f.read_text(encoding="utf-8", errors="replace").splitlines() if ": " in ln)
                n_final, n_keep, n_review = int(kv["n_final"]), int(kv["n_keep"]), int(kv["n_review"])
            except KeyError:
                skipped["no n_final/n_keep"] += 1
                continue
            except Exception:
                skipped["unreadable"] += 1
                continue
            rows.append((area.name, task.name, sd.name, n_review, n_final, n_keep, kv.get("merges_logged", "?"), kv.get("ui", "matlab")))
print(f"sessions with a review_meta.txt that has n_final and n_keep: {len(rows)}; skipped: {skipped}")
for area in sorted({r[0] for r in rows}):
    rr = [r for r in rows if r[0] == area]
    fin = np.array([r[4] for r in rr]); keep = np.array([r[5] for r in rr])
    gap = fin - keep
    print(f"{area}: {len(rr)} sessions, {int(fin.sum())} final neurons, {int(keep.sum())} keep labels; "
          f"final neurons without a keep label: {int(gap.sum())} = {100 * gap.sum() / max(fin.sum(), 1):.1f}%")
    share = gap / np.maximum(fin, 1)
    print(f"   per session: median {100 * np.median(share):.1f}%, 90th percentile {100 * np.percentile(share, 90):.1f}%, "
          f"max {100 * share.max():.1f}%; sessions with none: {int((gap == 0).sum())}; with n_keep > n_final: {int((gap < 0).sum())}")
fin = np.array([r[4] for r in rows]); keep = np.array([r[5] for r in rows]); gap = fin - keep
print(f"ALL: {len(rows)} sessions, {int(fin.sum())} final neurons, {int(gap.sum())} of them without a keep label "
      f"({100 * gap.sum() / fin.sum():.1f}%)")
worst = sorted(rows, key=lambda r: -(r[4] - r[5]) / max(r[4], 1))[:6]
for r in worst:
    print(f"   largest share: {r[0]}/{r[1]}/{r[2]}: n_review {r[3]}, n_final {r[4]}, n_keep {r[5]}, merges logged {r[6]}")
