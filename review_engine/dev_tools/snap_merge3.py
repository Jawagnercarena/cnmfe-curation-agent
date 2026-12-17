"""Scratch: snapshots of the merge step's own screen (hidden window, stand-in
engine in a temp folder, a real session read-only).
Usage: snap_merge3.py <agent_dir> <session_dir> <out_dir>"""
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as Ev

import numpy as np

agent, sd, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, agent)
from review_ui import app as A, protocol  # noqa: E402
from review_ui.fake_engine import FakeEngine  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.review_app import ReviewApp  # noqa: E402
from review_ui.session_files import load_cn_pnr, load_session  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
sess = load_session(sd)
movie = Movie(sd)
ms = compute_movie_stats(movie)
Cn, pnr, factor, _ = load_cn_pnr(sd, movie.d1, movie.d2)
folder = Path(tempfile.mkdtemp(prefix="acorn_snap_"))
protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
protocol.touch_window_alive(folder)
fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder, grace=900)
app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                field_scan=False, hidden=True)
fake.start()


def pump(cond, timeout=180.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.root.update()
        time.sleep(0.01)
    return cond()


def key(ks, ch=None):
    app._on_key(Ev(keysym=ks, char=ks if ch is None else ch))


def fclick(x, y, button=1):
    P = app.panels
    app._on_click(Ev(inaxes=P.ax_fov, xdata=float(x), ydata=float(y), button=button))
    app._on_release(Ev(inaxes=P.ax_fov, xdata=float(x), ydata=float(y), button=button))


def snap(name):
    app._redraw()
    app.root.update()
    app.panels.snapshot(out / name)
    print(f"{name}: {app.last_msg[:300]}")


def side(name):
    (out / name).write_text(app.var_banner.get() + "\n" + app.var_pos.get() + "\n"
                            + app.var_counts.get() + "\n\n" + app.txt.get("1.0", "end")
                            + "\n--- key list ---\n" + app.lbl_help.cget("text") + "\n",
                            encoding="ascii", errors="replace")


assert pump(lambda: app.mode == "pass")
key("e")
app._card_choose("End the pass")
assert pump(lambda: app.mode == "ask")
app._card_choose("Skip")
assert pump(lambda: app.mode == "ask" and app.req.get("key") == "pre_video_merge")
app._card_choose("Yes")
assert pump(lambda: app.mode == "merge")
m, P = app.m, app.panels
print(f"merge step: {app.sess.K} neurons, {len(app.sugg)} suggested pairs")
snap("8_merge_screen_start.png")
count = np.zeros(app.sess.d1 * app.sess.d2, np.int32)
for px in m.outline_px:
    count[px] += 1
best = int(np.argmax(count))
row, col = divmod(best, app.sess.d2)
print(f"most stacked point: x {col}, y {row}, inside {int(count[best])} outlines")
app._on_click(Ev(inaxes=P.ax_fov, xdata=col - 45.0, ydata=row - 45.0, button=1))
app._on_motion(Ev(inaxes=P.ax_fov, xdata=col + 20.0, ydata=row + 20.0, button=1))
app._on_motion(Ev(inaxes=P.ax_fov, xdata=col + 45.0, ydata=row + 45.0, button=1))
app._on_release(Ev(inaxes=P.ax_fov, xdata=col + 45.0, ydata=row + 45.0, button=1))
print("after the drag:", app.last_msg[:200])
for i in range(3):
    fclick(col, row)
snap("9_merge_zoomed_three_picked.png")
side("9_merge_side.txt")
key("Return")
key("x")
snap("10_merge_group_made_then_suggestion.png")
side("10_merge_side.txt")
app.root.update_idletasks()
others = sum(w.winfo_reqheight() for w in app.side.winfo_children() if w is not app.txt)
print(f"side panel in the merge step: key list {app.lbl_help.winfo_reqwidth()} x "
      f"{app.lbl_help.winfo_reqheight()} px, buttons {app.row_merge.winfo_reqwidth()} px wide "
      f"(panel {A.SIDE_W - 16} px); list box gets about {A.WIN_H - others - 16} px")
key("e")
print("finish card:\n" + app.card["frame"].winfo_children()[1].cget("text"))
app._card_choose("Back to the merge step")
app.quit()
app._card_choose("Stop MATLAB and close")
fake.join(timeout=10)
shutil.rmtree(folder, ignore_errors=True)        # the temp folder made above, nothing else
after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sd.iterdir()}
print("session folder unchanged:", before == after)
