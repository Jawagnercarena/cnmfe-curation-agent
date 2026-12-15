"""Scratch: requested sizes of the review window's side panel (hidden window,
stand-in engine, synthetic session in a temp folder).  Usage: side_sizes.py <agent_dir>"""
import sys
import tempfile
import time
from pathlib import Path

agent = sys.argv[1]
sys.path.insert(0, agent)
from review_ui import app as A, protocol, synth  # noqa: E402
from review_ui.fake_engine import FakeEngine  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.review_app import HELP, MERGE_KEYS, ReviewApp  # noqa: E402
from review_ui.session_files import load_cn_pnr, load_session  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    sd, truth = synth.make_session(td, d1=64, d2=80, T=400)
    folder = Path(td) / "ui"
    folder.mkdir()
    protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
    protocol.touch_window_alive(folder)
    sess = load_session(sd)
    movie = Movie(sd)
    ms = compute_movie_stats(movie, n_pairs=60)
    Cn, pnr, factor, _ = load_cn_pnr(sd, movie.d1, movie.d2)
    fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder)
    app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                    field_scan=False, hidden=True)
    fake.start()
    t0 = time.time()
    while app.mode != "pass" and time.time() - t0 < 20:
        app.root.update()
        time.sleep(0.01)
    app.root.update_idletasks()
    others = sum(w.winfo_reqheight() for w in app.side.winfo_children() if w is not app.txt)
    line_px = app.txt.tk.call("font", "metrics", app.txt.cget("font"), "-linespace")
    need = app.m.stats_text(app.pos).count("\n") + 1
    room = A.WIN_H - others - 16
    print(f"review key list: {len(HELP.splitlines())} lines, widest {max(len(s) for s in HELP.splitlines())} "
          f"characters; requested {app.lbl_help.winfo_reqwidth()} x {app.lbl_help.winfo_reqheight()} px "
          f"(panel is {A.SIDE_W - 16} px wide)")
    print(f"everything but the statistics: {others} px of the {A.WIN_H} px window; statistics box "
          f"gets about {room} px = {room // int(line_px)} lines of {line_px} px; this cell's statistics "
          f"need {need} lines")
    print(f"merge key list: widest {max(len(s) for s in MERGE_KEYS.splitlines())} characters "
          f"(the statistics box is {app.txt.cget('width')} characters wide)")
    app.quit()
    app._card_choose("Stop MATLAB and close")
    fake.join(timeout=10)
