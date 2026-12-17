"""Red team 2026-12: what a VISIBLE window would do when its handler of a new
request throws (here: a pass with zero neurons; any other exception in
review_app._begin_request behaves the same).  Python only: synthetic session,
stand-in engine, window hidden but NOT on autopilot, so the window's own error
handling runs as it would for a person.

Run: <PYTHON_EXE> py_lost_request.py
"""
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as Ev

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from review_ui import protocol, synth  # noqa: E402
from review_ui.fake_engine import FakeEngine  # noqa: E402
from review_ui.movie import Movie, compute_movie_stats  # noqa: E402
from review_ui.review_app import ReviewApp  # noqa: E402
from review_ui.session_files import load_cn_pnr, load_session  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    sd, _ = synth.make_session(td, d1=64, d2=96, T=600)
    folder = Path(td) / "ui"
    folder.mkdir()
    protocol.write_lock(folder, protocol.new_token(), session=str(sd), fake=True)
    protocol.touch_window_alive(folder)
    sess = load_session(sd)
    fake = FakeEngine(sd, sess.footprints, sess.C, sess.C_raw, sess.S, folder=folder, grace=600)
    movie = Movie(sd)
    ms = compute_movie_stats(movie, n_pairs=60)
    Cn, pnr, factor, _ = load_cn_pnr(sd, movie.d1, movie.d2)
    app = ReviewApp(sd, folder, movie, ms, Cn=Cn, pnr=pnr, pnr_factor=factor, fake=fake,
                    field_scan=False, hidden=True)
    fake.start()

    def pump(cond, timeout=20.0):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            app.root.update()
            time.sleep(0.01)
        return cond()

    def key(ks, ch=None):
        app._on_key(Ev(keysym=ks, char=ks if ch is None else ch))

    assert pump(lambda: app.mode == "pass")
    for _ in range(app.sess.K):
        key("d")
    key("e")
    app._card_choose("End the pass")
    for want in ("Skip", "Skip"):
        assert pump(lambda: app.mode == "ask" and app.card is not None)
        app._card_choose(want)
    pump(lambda: False, timeout=6.0)                  # let the window see the next request
    req = protocol.pending_request(folder, token=app.token)
    print("after every neuron was deleted and both questions were answered 'Skip':")
    print(f"  the engine's pending request: {req['kind']} {req['seq']} with n = {req.get('n')}")
    print(f"  window mode: {app.mode!r}; banner: {app.var_banner.get()!r}; a card is up: {app.card is not None}")
    errs = [ln for ln in app._log_lines if "WINDOW ERROR" in ln]
    print(f"  WINDOW ERROR lines in the text output: {len(errs)}; the last: {errs[-1] if errs else None}")
    print(f"  the window has marked request {app.seen_seq} as seen: it will not look at it again")
    print(f"  stand-in engine still waiting for the reply: {fake.is_alive()}")
    pump(lambda: False, timeout=5.0)
    print(f"  5 s later: mode {app.mode!r}, engine waiting {fake.is_alive()}, reply written: "
          f"{protocol.rep_path(folder, req['seq']).is_file()}")
    from review_ui.app import ViewerApp
    ViewerApp.quit(app)
