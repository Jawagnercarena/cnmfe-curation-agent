"""Red team 2026-12: a digit typed for "jump to candidate" while the window
waits for MATLAB, and the question card that MATLAB's next request puts up.

While MATLAB computes (minutes for an update at full size) the last neuron set
stays on screen and can be browsed; "12 Enter" jumps to candidate 12.  A card
takes every key, and a digit answers it once the card is 0.6 s old
(review_app.CARD_GUARD).  The "Final Check" card's third button is "Save now".

Python only: synthetic session, stand-in engine, hidden window, real key
handlers.  Run: <PYTHON_EXE> py_digit_answers_card.py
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
from review_ui.review_app import ReviewApp, CARD_GUARD  # noqa: E402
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

    def card(title):
        assert pump(lambda: app.mode == "ask" and app.card is not None and app.card["title"] == title), title

    assert pump(lambda: app.mode == "pass")          # pass 1: nothing marked
    key("e"); app._card_choose("End the pass")
    card("Intermediate Update"); app._card_choose("Skip")
    card("Pre-Video Merge"); app._card_choose("Skip")
    assert pump(lambda: app.mode == "pass")          # the video pass
    key("e"); app._card_choose("End the pass")
    card("Video Review"); app._card_choose("No, continue")
    card("Manual Merge")
    # the reviewer answers Skip, MATLAB runs the final update; meanwhile the reviewer
    # browses the set that is still on screen and starts typing a candidate number
    app._card_choose("Skip")
    print(f"window mode after 'Manual Merge: Skip': {app.mode!r}; the last set is still shown "
          f"({app.sess.K} neurons), keys go to the viewer")
    key("1")
    print(f"  typed '1' -> {app.last_msg!r}")
    card("Final Check")                               # MATLAB's next question arrives
    print(f"  card up: {app.card['title']!r} with buttons {app.card['buttons']}")
    time.sleep(CARD_GUARD + 0.1)
    key("3")                                          # the second digit of '13'
    pump(lambda: fake.result is not None, timeout=10)
    print(f"  typed '3' {CARD_GUARD + 0.1:.1f} s after the card appeared -> the engine got: "
          f"{[ln for ln in fake.log if 'final_check' in ln]}; engine result: "
          f"{(fake.result or {}).get('status')}")
    print("  (with MATLAB as the engine, 'Save now' writes labels.mat and every output and "
          "clears the checkpoint)")
    from review_ui.app import ViewerApp
    ViewerApp.quit(app)
