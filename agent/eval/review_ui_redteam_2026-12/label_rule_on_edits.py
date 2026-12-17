"""Red team 2026-12: the label rule applied to the edits alone.

For the split and trimmed cells of one real-MATLAB mini run: the cosine between
the review candidate's footprint and what the edit leaves of it (and each part
split off), BEFORE any update moves anything.  The save labels a candidate keep
when a final footprint matches it at cosine > 0.60 (CNMFe_final_save.m:688).
For a footprint cut by a mask the cosine is sqrt(share of the SQUARED weight
that is left); the window's message reports the share of the weight itself.

Usage: label_rule_on_edits.py <.review_ui folder> <seq of the edited pass>
"""
import sys
from pathlib import Path
import numpy as np
import scipy.io as sio
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import orient, protocol

d, seq = Path(sys.argv[1]), int(sys.argv[2])
st = protocol.load_state(d, seq)
rep = sio.loadmat(str(protocol.rep_path(d, seq)))
splits, trims = protocol.read_reply_edits(rep, st["d1"], st["d2"])
imgs = orient.fcols_to_images(st["A"].toarray(), st["d1"], st["d2"]).astype(np.float64)
pos = {int(i): k for k, i in enumerate(st["ids"])}


def cos(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / den) if den > 0 else 0.0


for ident in sorted({i for i, _ in splits} | set(trims)):
    fp = imgs[pos[ident]]
    left = fp.copy()
    parts = []
    for i, mask in splits:
        if i == ident:
            parts.append(np.where(mask, left, 0.0))
            left[mask] = 0
    if ident in trims:
        left[~trims[ident]] = 0
    what = ("split x%d" % len(parts) if parts else "") + (" + trim" if ident in trims and parts else "trim" if ident in trims else "")
    c = cos(fp, left)
    line = (f"id {ident:3d} ({what}): the cell keeps {100 * left.sum() / fp.sum():.0f}% of the weight, "
            f"{100 * (left ** 2).sum() / (fp ** 2).sum():.0f}% of the squared weight -> cosine {c:.2f} -> "
            f"{'keep' if c > 0.60 else 'DELETE'} by the rule")
    for n, p in enumerate(parts, 1):
        cp = cos(fp, p)
        line += f"; part {n}: cosine {cp:.2f}" + (" (above 0.60)" if cp > 0.60 else "")
    print(line)
