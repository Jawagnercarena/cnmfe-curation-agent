"""
review_gui.py -- launcher for the ACORN review window (agent/review_ui/).

Phase 1 command:

    <PYTHON_EXE> agent/review_gui.py view <session>

<session> is a session folder, or just its name (looked up under DATA_PARENT).
`view` is a read-only viewer: it reads the session's headless outputs and its
movie, starts no MATLAB, and writes nothing into the session folder and nothing
to the server.  Marks made in the window are in memory only and are gone when
it closes.  The one thing it writes is its own log (see "Window log" below).

Options:
    --start N            open on the N-th candidate of the review set (1-based)
    --no-field-scan      skip the one pass over the whole movie (the 'field' row
                         of the strip and the field-jump count stay empty)
    --area NAME          show the kept-cell ranges measured for this area in the
                         statistics panel (default: the area folder the session
                         is in; agent/review_stats_reference.py measures them)
    --selfcheck OUTDIR   run a scripted pass with the window hidden, write
                         timings and snapshots to OUTDIR, and exit.  OUTDIR must
                         not be inside the session folder.

The review itself (keep / delete / motion, split, trim, the merge step and
every question):

    <PYTHON_EXE> agent/review_gui.py review <session> [--engine-root DIR]

starts CNMFe_final_save.m under `matlab -batch` as the engine and shows its
prompts and passes in the window.  MATLAB keeps the step sequence, the updates,
the checkpoints and the save; it writes the same outputs into the session
folder as a MATLAB review.  A split, a trim or a merge is drawn or picked in
the window and computed by MATLAB.  The window itself writes only into
<session>/.review_ui/.  The engine needs a CNMFe_final_save.m that has the
review-window hooks; --engine-root (or ACORN_REVIEW_ENGINE_ROOT) names the
checkout that holds it.

    review <session> --fake      the same window against a Python stand-in for
                                 MATLAB: nothing is computed, nothing is saved,
                                 and nothing is written into the session folder
    status <session>             what is known about the session's engine
    stop <session>               ask the engine to stop (keeps its checkpoint)

Window log.  The window writes every line of its text output and every error to
a log file as it happens, so that a window that dies leaves a trace:
    review    <session>/.review_ui/window_<time>.log (next to the engine's log)
    view      DATA_PARENT/.review_logs/view_<session>_<time>.log
    --selfcheck OUT   in OUT;   review --fake   none;   --log-dir DIR   in DIR
Logs are never deleted or rotated by this program, and never written to a
network path.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

AGENT = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT))

from local_config import DATA_PARENT  # noqa: E402


def resolve_session(arg: str) -> Path:
    """A folder path as given, or a session name found exactly once under
    DATA_PARENT/<area>/<task>/.  Dot folders are never searched."""
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    hits = []
    if DATA_PARENT.is_dir():
        for area in sorted(DATA_PARENT.iterdir()):
            if not area.is_dir() or area.name.startswith("."):
                continue
            for task in sorted(area.iterdir()):
                if not task.is_dir() or task.name.startswith("."):
                    continue
                cand = task / arg
                if cand.is_dir():
                    hits.append(cand)
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SystemExit(f"No session folder named '{arg}' under {DATA_PARENT} "
                         f"(and it is not a path to a folder).")
    raise SystemExit("Session name is ambiguous; give the full path. Found:\n  "
                     + "\n  ".join(str(h) for h in hits))


def prepare(session_dir: Path, say=print):
    """Load everything the window needs.  Returns (sess, movie, mstats, model,
    orientation).  Read-only."""
    from review_ui.model import ReviewModel
    from review_ui.movie import Movie, compute_movie_stats
    from review_ui.session_files import load_session
    import numpy as np

    t0 = time.time()
    say(f"Session: {session_dir}")
    if (session_dir / "review_checkpoint.mat").is_file():
        say("  NOTE: review_checkpoint.mat is present -- a MATLAB review of this "
            "session is in progress or was interrupted. The viewer only reads.")
    sess = load_session(session_dir)
    say(f"  layout {sess.layout}: {sess.n_files} cells in the files, {sess.n_auto} "
        f"auto-rejected, {sess.K} shown; frame {sess.d1} x {sess.d2}, {sess.T} frames "
        f"({time.time() - t0:.1f} s)")
    for note in sess.notes:
        say(f"  NOTE: {note}")

    movie = Movie(session_dir)
    say(f"  movie: {movie.path.name} ({movie.source}), {movie.T} frames, {movie.dtype}")
    if (movie.d1, movie.d2) != (sess.d1, sess.d2):
        movie.close()
        raise SystemExit(f"Movie frame is {movie.d1} x {movie.d2} but the footprints are "
                         f"{sess.d1} x {sess.d2}; not opening.")
    if movie.T != sess.T:
        movie.close()
        raise SystemExit(f"Movie has {movie.T} frames but the traces have {sess.T}; "
                         f"not opening.")

    t1 = time.time()
    last = [0.0]

    def prog(done, total):
        if time.time() - last[0] > 2.0 or done == total:
            last[0] = time.time()
            say(f"  sampling frames for the display limits: {done}/{total} pairs")

    mstats = compute_movie_stats(movie, progress=prog)
    say(f"  display limits {mstats.lo:.0f}..{mstats.hi:.0f}, median pixel noise "
        f"{float(np.median(mstats.noise)):.2f} grey levels ({time.time() - t1:.1f} s)")

    t2 = time.time()
    model = ReviewModel(sess, progress=lambda m: say(f"  computing {m} ..."))
    model.attach_movie_stats(mstats)
    n_base = int(np.isfinite(model.dff_scale).sum())
    say(f"  display dF/F baseline for {n_base} of {sess.K} cells ({time.time() - t2:.1f} s)")

    # orientation guard: where cells brighten has to be where their footprints are
    orientation = model.orientation_check(movie)
    verdict = {True: "OK", False: "FAILED", None: "not determined"}[orientation["ok"]]
    say(f"  orientation check: {verdict} -- {orientation['detail']}")
    say(f"  ready in {time.time() - t0:.1f} s")
    return sess, movie, mstats, model, orientation


def load_reference(session_dir: Path, area=None, say=print):
    """Kept-cell ranges for the statistics panel, or None.  Read-only."""
    from review_ui import reference
    name = reference.area_of(session_dir, area)
    ref = reference.load(name)
    if ref is not None:
        say(f"  statistics reference: {ref.area}, {ref.n_sessions} labelled sessions "
            f"(measured {ref.made})")
    elif name:
        say(f"  statistics reference: no file for area '{name}'; numbers are shown without "
            f"kept-cell ranges")
    else:
        say("  statistics reference: none (the session is not under an area that has one; "
            "--area NAME picks one)")
    return ref


def start_window_log(mode: str, session_dir: Path, args, ui_folder=None):
    """The window's own log (review_ui/winlog.py), or None.  Never stops the
    window: when no log can be opened, the reason is printed and that is all."""
    from review_ui import winlog
    for name in ("log_dir", "selfcheck"):
        given = getattr(args, name, None)
        if given:
            out = Path(given).resolve()
            if session_dir == out or session_dir in out.parents:
                raise SystemExit(f"--{name.replace('_', '-')} must not be inside the session folder.")
    directory, why = winlog.log_directory(
        mode, session_dir, DATA_PARENT, log_dir=getattr(args, "log_dir", None),
        selfcheck=getattr(args, "selfcheck", None), ui_folder=ui_folder,
        fake=bool(getattr(args, "fake", False)))
    if directory is None:
        print(f"  window log: {why}")
        return None
    in_ui = ui_folder is not None and Path(directory) == Path(ui_folder)
    log = winlog.open_log(directory, "window" if in_ui else f"{mode}_{session_dir.name}")
    if log is not None:
        winlog.install_hooks(log)
        log.line(f"{mode} {session_dir}")
    return log


def cmd_view(args) -> int:
    from review_ui import winlog
    session_dir = resolve_session(args.session)
    log = start_window_log("view", session_dir, args)
    say = winlog.tee(log)
    try:
        sess, movie, mstats, model, orientation = prepare(session_dir, say=say)
        from review_ui.app import ViewerApp
        ref = load_reference(session_dir, args.area, say=say)
        app = ViewerApp(sess, movie, mstats, model, orientation=orientation,
                        field_scan=not args.no_field_scan, selfcheck=args.selfcheck,
                        start=max(0, args.start - 1), ref=ref, winlog=log)
        app.run()
    finally:
        if log is not None:
            log.close()
    return 0


def cmd_review(args) -> int:
    import json
    import tempfile
    from review_ui import engine, protocol
    from review_ui.movie import Movie, compute_movie_stats
    from review_ui.session_files import load_cn_pnr

    session_dir = resolve_session(args.session)
    print(f"Session: {session_dir}")
    autopilot = None
    if args.autopilot:
        autopilot = json.loads(Path(args.autopilot).read_text(encoding="utf-8"))
    movie = Movie(session_dir)
    print(f"  movie: {movie.path.name} ({movie.source}), {movie.d1} x {movie.d2}, "
          f"{movie.T} frames, {movie.dtype}")
    proc = log = fake = wlog = None
    try:
        if args.fake:
            from review_ui.fake_engine import FakeEngine
            from review_ui.session_files import load_session
            sess = load_session(session_dir)
            folder = Path(tempfile.mkdtemp(prefix="acorn_review_fake_"))
            protocol.write_lock(folder, protocol.new_token(), session=str(session_dir),
                                fake=True)
            protocol.touch_window_alive(folder)
            fake = FakeEngine(session_dir, sess.footprints, sess.C, sess.C_raw, sess.S,
                              folder=folder, grace=600)
            print(f"  STAND-IN ENGINE (no MATLAB): nothing is computed or saved; its files go "
                  f"to {folder}, nothing is written into the session folder")
        else:
            ck = session_dir / "review_checkpoint.mat"
            if ck.is_file() and not protocol.ui_dir(session_dir).is_dir() and not args.take_over:
                raise SystemExit(
                    "This session has a review_checkpoint.mat that the review window did not "
                    "make: a MATLAB review of it was started.\nIf that MATLAB review is still "
                    "open, do NOT start a second one here. If it is over (crashed or closed), "
                    "run again with --take-over; the engine then asks whether to resume from "
                    "the checkpoint.")
            try:
                run = engine.launch(session_dir, engine_root=args.engine_root, pool=args.pool)
            except engine.EngineError as exc:
                raise SystemExit(f"Not started: {exc}")
            proc, log, folder = run["proc"], run["log"], run["folder"]
            print(f"  MATLAB engine started from {run['root']} (launcher pid {proc.pid}); "
                  f"its log: {log}")
        mstats = compute_movie_stats(movie)
        print(f"  display limits {mstats.lo:.0f}..{mstats.hi:.0f}")
        Cn, pnr, pnr_factor, notes = load_cn_pnr(session_dir, movie.d1, movie.d2)
        for note in notes:
            print(f"  NOTE: {note}")
        wlog = start_window_log("review", session_dir, args,
                                ui_folder=None if args.fake else folder)
        if wlog is not None and log is not None:
            wlog.line(f"MATLAB engine log: {log}")
        ref = load_reference(session_dir, args.area)
        from review_ui.review_app import ReviewApp
        app = ReviewApp(session_dir, folder, movie, mstats, Cn=Cn, pnr=pnr,
                        pnr_factor=pnr_factor, proc=proc, log_path=log, fake=fake,
                        autopilot=autopilot, field_scan=not args.no_field_scan, ref=ref,
                        winlog=wlog)
        if fake is not None:
            fake.start()
    except BaseException:
        if proc is not None:
            engine.kill_launched(proc)        # the engine this command just started
        movie.close()
        if wlog is not None:
            wlog.close()
        raise
    try:
        app.run()
    finally:
        if wlog is not None:
            wlog.block("what was answered", "\n".join(app.report) or "(nothing)")
            wlog.close()
    if fake is not None:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)   # the temp folder made above, nothing else
    if args.report:
        Path(args.report).write_text("\n".join(app.report) + "\n", encoding="ascii",
                                     errors="replace")
    if autopilot is not None:
        print("\n".join(app.report))
        return app.exit_code
    if proc is not None and proc.poll() is None:
        print("The window is closed; MATLAB is still running. It stops by itself after 10 "
              "minutes without a window, or now with:  review_gui.py stop <session>")
    return 0


def cmd_status(args) -> int:
    from review_ui import engine
    session_dir = resolve_session(args.session)
    st = engine.status(session_dir)
    print(f"Session: {session_dir}")
    if st["lock"] is None:
        print("  no review-window folder (.review_ui): no engine was started here")
        return 0
    eng = st["engine"]
    print(f"  engine: {'MATLAB pid ' + str(eng['pid']) if eng else 'none recorded for the current lock'}"
          f"; running: {st['alive']}; last heartbeat {st['heartbeat_age']:.0f} s ago")
    print(f"  requests so far: {len(st['requests'])}; pending: "
          f"{st['pending']['kind'] + ' ' + str(st['pending']['seq']) if st['pending'] else 'none'}")
    return 0


def cmd_stop(args) -> int:
    from review_ui import engine
    session_dir = resolve_session(args.session)
    print(engine.stop(session_dir))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ACORN review window")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("view", help="read-only viewer (writes nothing)")
    v.add_argument("session", help="session folder, or a session name under DATA_PARENT")
    v.add_argument("--start", type=int, default=1, help="open on the N-th candidate")
    v.add_argument("--no-field-scan", action="store_true",
                   help="skip the pass over the whole movie")
    v.add_argument("--selfcheck", metavar="OUTDIR", default=None,
                   help="scripted run with the window hidden; write results to OUTDIR")
    v.add_argument("--area", default=None,
                   help="area whose kept-cell ranges to show (default: from the folder)")
    v.add_argument("--log-dir", default=None,
                   help="folder for the window's own log (default: DATA_PARENT/.review_logs)")
    v.set_defaults(fn=cmd_view)
    r = sub.add_parser("review", help="the review, with MATLAB as the engine")
    r.add_argument("session", help="session folder, or a session name under DATA_PARENT")
    r.add_argument("--engine-root", default=None,
                   help="checkout whose CNMFe_final_save.m has the review-window hooks")
    r.add_argument("--pool", type=int, default=None,
                   help="open a MATLAB process pool of this size first (default: MATLAB's own)")
    r.add_argument("--fake", action="store_true",
                   help="Python stand-in for MATLAB: nothing computed, nothing saved")
    r.add_argument("--take-over", action="store_true",
                   help="go on although a MATLAB-made review checkpoint exists")
    r.add_argument("--no-field-scan", action="store_true",
                   help="skip the pass over the whole movie")
    r.add_argument("--autopilot", metavar="SPEC", default=None,
                   help="scripted answers; the window stays hidden (tests)")
    r.add_argument("--report", metavar="FILE", default=None,
                   help="write what was answered to FILE")
    r.add_argument("--area", default=None,
                   help="area whose kept-cell ranges to show (default: from the folder)")
    r.add_argument("--log-dir", default=None,
                   help="folder for the window's own log (default: <session>/.review_ui)")
    r.set_defaults(fn=cmd_review)
    st = sub.add_parser("status", help="what is known about the session's engine")
    st.add_argument("session")
    st.set_defaults(fn=cmd_status)
    sp = sub.add_parser("stop", help="ask the session's engine to stop")
    sp.add_argument("session")
    sp.set_defaults(fn=cmd_stop)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
