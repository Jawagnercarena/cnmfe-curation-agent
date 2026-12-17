"""Render the changed panels off-screen from a RECORDED review, to look at them:
real footprints, traces and movie, no window and no MATLAB.  Read-only on the
session; writes PNG files into <out dir>.

    render_check.py <agent dir> <session folder with .review_ui> <out dir> [pass seq] [merge seq]
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, sys.argv[1])
from review_ui import display as D, protocol  # noqa: E402
from review_ui.merge_panels import MergePanels  # noqa: E402
from review_ui.model import ReviewModel  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats, whole_field_disturbance  # noqa: E402
from review_ui.panels import Panels, field_modes  # noqa: E402
from review_ui.session_files import load_cn_pnr  # noqa: E402

sess_dir, out = Path(sys.argv[2]), Path(sys.argv[3])
pass_seq = int(sys.argv[4]) if len(sys.argv) > 4 else 5
merge_seq = int(sys.argv[5]) if len(sys.argv) > 5 else 4
ui = sess_dir / ".review_ui"
out.mkdir(parents=True, exist_ok=True)
movie = Movie(sess_dir)
t0 = time.time()
ms = compute_movie_stats(movie)
print(f"movie statistics {time.time() - t0:.1f} s; SD image: min {ms.std_img.min():.2f}, "
      f"median {np.median(ms.std_img):.2f}, 99.9th percentile {np.percentile(ms.std_img, 99.9):.2f}, "
      f"max {ms.std_img.max():.2f} grey levels")
chk = ms.sample.astype(np.float64).std(axis=0)
print(f"SD image against numpy's std of the same sample: largest difference {np.abs(chk - ms.std_img).max():.2e}")
t0 = time.time()
dist = whole_field_disturbance(movie, ms.mean_img)
print(f"whole-field scan {time.time() - t0:.1f} s")
Cn, pnr, factor, _notes = load_cn_pnr(sess_dir, movie.d1, movie.d2)
N = int(protocol.read_request(ui, 1)["n_review"])
num, n_cand, _ = protocol.candidate_numbers(sess_dir, N)


def model_of(seq):
    st = protocol.load_state(ui, seq)
    s = protocol.state_to_session(st, sess_dir, num, n_cand, Cn=Cn, pnr=pnr, pnr_factor=factor)
    m = ReviewModel(s)
    m.attach_movie_stats(ms)
    m.set_disturbance(dist)
    return st, s, m


# the review panels: one cell, the field as the standard-deviation image, the
# whole-field line on the whole-session trace
st, s, m = model_of(pass_seq)
fig = Figure(figsize=(13.5, 9.9), dpi=100)
FigureCanvasAgg(fig)
P = Panels(fig, m, ms)
print("field images key i steps through:", field_modes(s, ms))
k = int(np.argmax(s.C_raw.max(axis=1)))
m.ensure_box_lim(k, ms)
P.show_neuron(k)
clip = m.clip_window(k, 0)
P.set_clip(clip, movie.frames(clip[0], clip[1]), "render")
P.show_frame(0)
P.snapshot(out / "pass_before_field.png")
P.set_field_z(m.field_z)
for _ in range(len(field_modes(s, ms)) + 1):
    if P.bg_mode == "std":
        break
    P.cycle_background()
P.show_neuron(k)
P.set_clip(clip, movie.frames(clip[0], clip[1]), "render")
P.show_frame(0)
P.snapshot(out / "pass_std_and_field_line.png")
z = np.asarray(m.field_z)
print(f"pass panels: cell #{int(s.cand_no[k])}; whole-field score: {int((z >= 12).sum())} of {len(z)} frames at or "
      f"above the threshold, max {z.max():.1f}; trace y limits {P.ax_trace.get_ylim()}, band axis {P.ax_trace_f.get_ylim()}")

# the merge screen: a group Julian made, overlaid and stacked, one outline lit up
st, s, m = model_of(merge_seq)
rep = __import__("scipy.io").io.loadmat(str(protocol.rep_path(ui, merge_seq)))
groups = protocol.read_reply_groups(rep)
ids = [int(i) for i in st["ids"]]
cells = [ids.index(i) for i in groups[0]]
fig2 = Figure(figsize=(13.5, 9.9), dpi=100)
FigureCanvasAgg(fig2)
MP = MergePanels(fig2, m, ms)
styles = [D.pick_style(i) for i in range(len(cells))]
img, tr = m.merge_preview(cells)
MP.show_picks([], [])
MP.snapshot(out / "merge_whole_field.png")
t0 = time.time()
for _ in range(3):
    fig2.canvas.draw()
print(f"merge screen, {s.K} outlines: full draw {1000 * (time.time() - t0) / 3:.0f} ms (off-screen)")
t0 = time.time()
for _ in range(3):
    fig.canvas.draw()
print(f"review panels: full draw {1000 * (time.time() - t0) / 3:.0f} ms (off-screen)")
for stacked, name in ((False, "merge_overlaid.png"), (True, "merge_stacked.png")):
    MP.stacked = stacked
    MP.show_picks(cells, styles, merged=img, merged_trace=tr)
    MP.fov_show_cells(cells)
    near = [j for j in np.argsort(np.hypot(*(m.cents - m.cents[cells[0]]).T)) if j not in cells][:1]
    MP.set_hover(near)
    MP.snapshot(out / name)
# the same, zoomed in time around the survivor's largest event (4 wheel steps)
peak = int(np.argmax(s.C_raw[cells[0]]))
for _ in range(4):
    MP.time_zoom(+1, peak)
for stacked, name in ((True, "merge_stacked_zoom.png"), (False, "merge_overlaid_zoom.png")):
    MP.stacked = stacked
    MP.show_picks(cells, styles, merged=img, merged_trace=tr)
    MP.snapshot(out / name)
print("merge screen: picked", [f"#{int(s.cand_no[c])}" for c in cells], "| lit up:",
      [f"#{int(s.cand_no[c])}" for c in near], "| written:", sorted(p.name for p in out.glob("*.png")))
movie.close()
