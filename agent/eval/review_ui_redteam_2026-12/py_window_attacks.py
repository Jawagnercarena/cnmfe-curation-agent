"""Red team 2026-12: attacks on the review window itself.  Python only: a
synthetic NON-SQUARE session in a temp folder, the stand-in engine, the window
hidden.  No MATLAB, nothing visible, nothing written outside the temp folder.

A  "What you see is what you cut".  The existing tests hand the window mouse
   events whose data coordinates are already filled in.  Here the figure is
   RENDERED, the bright cell is located in the rendered pixels of the clip panel,
   and real matplotlib MouseEvents (screen pixels only) are sent there.  The
   pixel column that would go to MATLAB is then decoded with plain column-major
   arithmetic (row = (i-1) mod d1, col = (i-1) div d1), not with orient.py, and
   has to sit on the cell.
B  A trim followed by a split of the same cell that takes everything the trim
   keeps: does the window accept it, and what does it send?
C  The next pass then holds a neuron with an all-zero footprint: does the
   window get through it?

Run:  <PYTHON_EXE> py_window_attacks.py
"""
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as Ev

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from review_ui import display as D  # noqa: E402
from review_ui import protocol, synth  # noqa: E402
from review_ui.fake_engine import FakeEngine  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.review_app import ReviewApp  # noqa: E402
from review_ui.session_files import load_cn_pnr, load_session  # noqa: E402

out = []


def say(msg):
    print(msg, flush=True)
    out.append(msg)


D1, D2 = 96, 150                       # rows, columns: not square, and columns > rows
CELLS = [{"r": 30, "c": 118, "onsets": list(range(60, 1100, 110)), "amp": 9.0,
          "sr": 3.0, "sc": 5.0},                                        # the test cell
         {"r": 70, "c": 40, "onsets": list(range(100, 1100, 190)), "amp": 2.0},
         {"r": 60, "c": 100, "onsets": [200, 600, 900], "amp": 2.0}]

with tempfile.TemporaryDirectory() as td:
    sd, truth = synth.make_session(td, d1=D1, d2=D2, T=1200, cells=CELLS, pixel_noise=1.0)
    folder = Path(td) / "ui"
    folder.mkdir()
    protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
    protocol.touch_window_alive(folder)
    sess = load_session(sd)
    fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder, grace=600)
    movie = Movie(sd)
    ms = compute_movie_stats(movie, n_pairs=100)
    Cn, pnr, factor, _ = load_cn_pnr(sd, movie.d1, movie.d2)
    app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                    field_scan=False, hidden=True)
    fake.start()

    def pump(cond, timeout=30.0):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            app.root.update()
            time.sleep(0.01)
        return cond()

    def akey(ks, ch=None):
        app._on_key(Ev(keysym=ks, char=ks if ch is None else ch))

    assert pump(lambda: app.mode == "pass"), "no pass"
    # the test cell: the one whose centre is at (30, 118)
    k = int(np.argmin(np.hypot(app.m.cents[:, 0] - 30, app.m.cents[:, 1] - 118)))
    app.goto(k)
    app.playing = False
    P, m, canvas = app.panels, app.m, app.canvas
    say(f"frame {D1} rows x {D2} columns; test cell centre (row, col) = "
        f"({m.cents[k, 0]:.1f}, {m.cents[k, 1]:.1f}); crop box {m.crop_box[k]}")

    # ---------------------------------------------------------------- A
    say("\nA. what is rendered on the clip panel against what a real mouse event selects")
    pk = int(app.panels.clip[2])
    app.fi = pk - int(app.panels.clip[0])          # the peak frame of the clip
    P.show_frame(app.fi)
    hide = [P.cur_clip, P.txt_clip, P.lc_extra_clip, P.ln_lasso]
    for a in hide:
        a.set_visible(False)
    for a in P.animated:
        a.set_animated(False)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba()).astype(np.float64)[..., :3].sum(axis=2)
    H, W = buf.shape
    bb = P.ax_clip.bbox                              # display pixels, origin bottom left
    x0, x1, y0, y1 = int(np.ceil(bb.x0)) + 2, int(bb.x1) - 2, int(np.ceil(bb.y0)) + 2, int(bb.y1) - 2
    sub = buf[H - y1:H - y0, x0:x1]                  # buffer rows run from the top
    thr = np.percentile(sub, 99.0)
    rr, cc = np.nonzero(sub >= thr)
    sx = x0 + cc.mean()
    sy = y1 - rr.mean()                              # back to bottom-left origin
    for a in P.animated:
        a.set_animated(True)
    for a in hide:
        a.set_visible(True)
    from matplotlib.backend_bases import MouseEvent

    probe = MouseEvent("button_press_event", canvas, sx, sy, button=1)
    say(f"   brightest 1% of the rendered clip panel: centred at screen ({sx:.1f}, {sy:.1f}) px")
    say(f"   a real mouse event there lands in the clip panel: {probe.inaxes is P.ax_clip}; "
        f"its data coordinates are x {probe.xdata:.1f}, y {probe.ydata:.1f}")
    err = float(np.hypot(probe.ydata - m.cents[k, 0], probe.xdata - m.cents[k, 1]))
    say(f"   distance from the cell's true centre (row = y, col = x): {err:.2f} px  -> "
        + ("ok" if err < 2.0 else "FAIL"))

    def real(name, x, y):
        canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))

    def drag_screen(corners):
        real("button_press_event", *corners[0])
        for q in corners[1:]:
            real("motion_notify_event", *q)
        real("button_release_event", *corners[-1])

    def screen_box(half_px):
        return [(sx - half_px, sy - half_px), (sx + half_px, sy - half_px),
                (sx + half_px, sy + half_px), (sx - half_px, sy + half_px)]

    # how many screen pixels is one image pixel on the clip panel?
    p0 = P.ax_clip.transData.transform((0.0, 0.0))
    p1 = P.ax_clip.transData.transform((1.0, 1.0))
    px_per = abs(p1[0] - p0[0])
    say(f"   one image pixel = {px_per:.2f} screen px on the clip panel (y axis runs "
        f"{'down' if p1[1] < p0[1] else 'UP'})")
    akey("s")
    drag_screen(screen_box(2.5 * px_per))            # about 5 x 5 image pixels round the bright spot
    mask = app.draw["mask"]
    ok_mask = mask is not None
    say(f"   outline drawn with real mouse events around the bright spot: preview made {ok_mask}")
    if ok_mask:
        cols = protocol._mask_columns([mask], D1, D2)          # what reply_pass sends
        idx = cols[:, 0].indices + 1                           # 1-based MATLAB linear indices
        r_m, c_m = (idx - 1) % D1, (idx - 1) // D1             # plain column-major arithmetic
        say(f"   pixels sent to MATLAB: {idx.size}; decoded column-major: rows "
            f"{r_m.min()}-{r_m.max()}, cols {c_m.min()}-{c_m.max()} (0-based)")
        err2 = float(np.hypot(r_m.mean() - m.cents[k, 0], c_m.mean() - m.cents[k, 1]))
        fp = truth["footprints"][0]
        inside = float(fp[r_m, c_m].sum() / fp.sum())
        say(f"   centre of those pixels vs the cell's true centre: {err2:.2f} px; they hold "
            f"{100 * inside:.0f}% of the true footprint's weight  -> "
            + ("ok" if err2 < 2.0 and inside > 0.05 else "FAIL"))
    akey("Escape")

    # ---------------------------------------------------------------- B
    say("\nB. trim to the core, then split the core off (same cell, trim not cancelled)")
    c_r, c_c = 30, 118
    T_box = [c_r - 2, c_r + 3, c_c - 3, c_c + 4]      # what the trim keeps
    S_box = [c_r - 4, c_r + 5, c_c - 6, c_c + 7]      # the split outline: holds all of T_box
    fp0 = app.sess.footprints[k].copy()
    akey("t")
    app.finish_outline(app._box_outline(T_box))
    akey("Return")
    say(f"   trim accepted: {m.trim_of(k) is not None}  ({app.last_msg[:90]})")
    akey("s")
    app.finish_outline(app._box_outline(S_box))
    msg_preview = app.last_msg
    akey("Return")
    n_split = len(m.splits_of(k))
    left = m.current_fp(k)
    say(f"   split accepted: {n_split == 1}  (preview said: {msg_preview[:110]} ...)")
    say(f"   footprint weight outside the split outline (untrimmed): "
        f"{float(fp0[~m.splits_of(k)[0]].sum()) if n_split else float('nan'):.2f} -- that is what "
        f"the window's check looks at")
    say(f"   what the cell keeps after BOTH edits (model.current_fp): {int((left > 0).sum())} pixels, "
        f"weight {float(left.sum()):.3f}  -> " + ("EMPTY FOOTPRINT ACCEPTED" if not left.any() else "not empty"))
    say(f"   side panel: {app.var_pos.get()!r}")
    akey("e")
    card = app.card
    say("   end-of-pass card: " + (card["title"] if card else "none") + " | warns about an empty "
        "cell: " + str(bool(card) and ("empty" in str(app.card["frame"].winfo_children()[1].cget("text")).lower()
                                       or "nothing left" in str(app.card["frame"].winfo_children()[1].cget("text")).lower())))
    seq = app.req["seq"]
    app._card_choose("End the pass")
    rep = sio.loadmat(str(protocol.rep_path(folder, seq)))
    say(f"   reply {seq}: split_ids {np.asarray(rep['split_ids']).ravel().tolist()}, trim_ids "
        f"{np.asarray(rep['trim_ids']).ravel().tolist()}, del_ids "
        f"{np.asarray(rep['del_ids']).ravel().tolist()}  (the cell is KEPT)")

    # ---------------------------------------------------------------- C
    say("\nC. the following passes hold a neuron with an all-zero footprint")
    errors = []
    app.root.report_callback_exception = lambda *a: errors.append(a)
    seen = 0
    t0 = time.time()
    while app.mode != "done" and time.time() - t0 < 60:
        app.root.update()
        time.sleep(0.01)
        if app.mode == "ask" and app.card is not None:
            title = app.card["title"]
            choice = {"Intermediate Update": "Skip", "Pre-Video Merge": "Skip",
                      "Video Review": "No, continue", "Manual Merge": "Skip",
                      "Final Check": "Save now"}[title]
            app._card_choose(choice)
        elif app.mode == "pass" and app.card is None:
            seen += 1
            zero = [j for j in range(app.sess.K) if not (app.sess.footprints[j] > 0).any()]
            say(f"   pass {app.req['seq']} ({app.req.get('view')}): K {app.sess.K}, neurons with an "
                f"all-zero footprint: {[int(app.sess.cand_no[j]) for j in zero]}")
            try:
                for j in range(app.sess.K):
                    app.goto(j)
                    app.root.update()
                if zero:
                    app.goto(zero[0])
                    say("   shown on that neuron -- " + app.var_pos.get().replace("\n", " | "))
                    say("   statistics panel lines for it: "
                        + " / ".join(t.strip() for t, _ in app.m.stats_rows(zero[0])[1:4]))
            except Exception as exc:                      # noqa: BLE001
                import traceback
                errors.append(traceback.format_exc())
                say(f"   EXCEPTION while showing the neurons: {type(exc).__name__}: {exc}")
            akey("e")
            app._card_choose("End the pass")
    say(f"   passes shown after the edit: {seen}; window errors: {len(errors)}; engine result: "
        f"{(fake.result or {}).get('status')}")
    for e in errors[:2]:
        say("   " + str(e)[-600:])
    try:
        app.quit()
    except Exception:
        pass

(HERE / "py_window_attacks.out").write_text("\n".join(out) + "\n", encoding="ascii", errors="replace")
