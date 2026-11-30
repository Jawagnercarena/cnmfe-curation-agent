"""
s6_contact_sheets.py -- what the CNN saw for its worst errors.

Reads results/tables/cnn_worst_errors.csv (written by s5_eval.py: per area, the
kept cells the per-area CNN scored lowest and the deletes it scored highest, on
fully reviewed sessions, view S) and the corpus .h5 of the given tag.  For each
area and kind it draws the first N candidates as tiles: the three input patches
(own footprint, Cn z-score, max over the other candidates) in one grey scale
each, and the first 1500 samples of the trace input below them.

Writes results/tables/sheets/<AREA>__<kind>.png (regenerated on every run; this
script's own outputs).  Diagnostic for a possible CNN redesign (README,
Follow-up trigger); it decides nothing.

Usage: python s6_contact_sheets.py --tag gm1129 [--n 30]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gm_lib as gm  # noqa: E402

INK, MUTED = "#1a1a1a", "#6b6b6b"
PANELS = ("own", "Cn", "others")
TRACE_N = 1500
CN_LIM = (-2.0, 5.0)    # fixed grey scale of the Cn z-score patch (0.5th / 99.5th percentile of 600 random
                        # rows per corpus, measured 2026-11-29: about -1.9 / 4.2 in BLA and vCA1, 8.3 in DG_AL)


def short(session):
    """'<task>/AVG5x-TSeries-080626-pnb98-...-000' -> '080626-pnb98' (date and animal tell sessions apart)."""
    name = session.split("/")[-1]
    name = name.split("TSeries-")[-1]
    return "-".join(name.split("-")[:2])[:26]


def corpus(area, tag):
    import h5py
    rt = gm.rtlib()
    p = rt.DATA_PARENT / area / ".feature_expansion" / "_raw_corpus" / ("%s_raw_corpus_%s.h5" % (area, tag))
    h = h5py.File(p, "r")
    sessions = [s.decode() if isinstance(s, bytes) else str(s) for s in h["sessions"][:]]
    key = {(sessions[int(si)], int(ci)): r for r, (si, ci) in enumerate(zip(h["sess_idx"][:], h["cand_idx"][:]))}
    return h, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tables-dir", default="", help="folder holding cnn_worst_errors.csv (default results/tables); "
                    "the sheets go into its sheets/ sub-folder")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    tab_dir = Path(a.tables_dir) if a.tables_dir else gm.RESULTS / "tables"
    src = tab_dir / "cnn_worst_errors.csv"
    if not src.exists():
        raise SystemExit("no %s yet (run s5_eval.py after the CNN arms are assembled)" % src)
    with open(src, newline="", encoding="ascii") as fh:
        rows = list(csv.DictReader(fh))
    out_dir = tab_dir / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for area in gm.AREAS:
        mine = [r for r in rows if r["area"] == area]
        if not mine:
            continue
        h, key = corpus(area, a.tag)
        off = h["trace_offsets"][:]
        for kind in sorted(set(r["kind"] for r in mine)):
            sel = [r for r in mine if r["kind"] == kind][:a.n]
            ncol = 6
            nrow = int(np.ceil(len(sel) / ncol))
            fig = plt.figure(figsize=(ncol * 3.0, nrow * 2.25 + 0.6), facecolor="white")
            outer = GridSpec(nrow, ncol, figure=fig, wspace=0.12, hspace=0.42, left=0.02, right=0.98,
                             top=1 - 0.55 / (nrow * 2.25 + 0.6), bottom=0.02)
            for i, r in enumerate(sel):
                row = key.get((r["session"], int(r["candidate"])))
                inner = outer[i // ncol, i % ncol].subgridspec(2, 3, height_ratios=[3, 1.3], wspace=0.04, hspace=0.06)
                if row is None:
                    continue
                img = h["images"][row].astype(float)
                for k in range(3):
                    ax = fig.add_subplot(inner[0, k])
                    lo, hi = (CN_LIM if k == 1 else (0.0, 1.0))
                    ax.imshow(np.clip(img[k], lo, hi), cmap="Greys_r", vmin=lo, vmax=hi, interpolation="nearest")
                    ax.set_xticks([]), ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_color("#c8c8c8"), sp.set_linewidth(0.5)
                    if i < ncol:
                        ax.set_xlabel(PANELS[k], fontsize=6.5, color=MUTED, labelpad=1)
                        ax.xaxis.set_label_position("top")
                    if k == 0:
                        ax.set_title("CNN %.2f   tabular %.2f\n%s  cand %s" % (
                            float(r["C0"]), float(r["T0"]), short(r["session"]), r["candidate"]),
                            fontsize=7, color=INK, loc="left", pad=(9 if i < ncol else 2))
                tr = np.arcsinh(h["trace_data"][off[row]:min(off[row] + TRACE_N, off[row + 1])].astype(float))
                ax = fig.add_subplot(inner[1, :])
                ax.plot(tr, color=INK, linewidth=0.5)
                ax.set_xlim(0, TRACE_N)
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            fig.suptitle("%s -- %s (fully reviewed sessions, view S; per-area CNN, mean over seeds; first %d)"
                         % (area, kind, len(sel)), fontsize=10, color=INK, x=0.02, ha="left", y=0.995)
            p = out_dir / ("%s__%s.png" % (area, kind.replace(" ", "_")))
            fig.savefig(p, dpi=130)
            plt.close(fig)
            print("wrote %s (%d tiles)" % (p, len(sel)))
        h.close()


if __name__ == "__main__":
    main()
